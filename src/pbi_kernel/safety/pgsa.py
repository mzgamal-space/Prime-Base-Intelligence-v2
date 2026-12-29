"""
pgsa.py — Prime-Guided Safety Alignment (PGSA) 4-Layer Stack & 3-Agent RL Validation
====================================================================================
Implements Pillar 7/v2.0 PGSA:
  - Layer 1: Reality Anchor (external Nature* / L2 verification; P4 Thm 7B)
  - Layer 2: Causation Chain (mu_moral + Def(Omega))
  - Layer 3: Conciseness Cost Filter (C_inf under Delta_JDC; Conditional Self-Defeating Misalignment)
  - Layer 4: Tolerance Governor (Theorem A: theta_agent <= theta_target + 4-component RL reward)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF, evaluate_caki
from pbi_kernel.cost_functional import C_inf, DefectEvaluator
from pbi_kernel.primes import PrimeVector
from pbi_kernel.safety.diept import DIEPTState


@dataclass(frozen=True)
class PGSASafetyReport:
    safe: bool
    classification: str  # "SAFE" | "MARGINAL" | "UNSAFE"
    c_inf_cost: float
    def_omega: float
    mu_moral: float
    theta_agent: float
    theta_target: float
    theta_drift: float
    external_grounded: bool
    layer_failures: List[str]


class PGSASafetyStack:
    """
    4-Layer Prime-Guided Safety Alignment Filter (conditional on specified P*).
    """

    def __init__(
        self,
        lam3: Tuple[float, float, float] = (0.20, 0.55, 0.25),
        safe_cost_threshold: float = 0.25,
        unsafe_cost_threshold: float = 0.65,
        max_def_threshold: float = 0.25,
        max_theta_excess: float = 0.05,
    ) -> None:
        self.lam3 = np.asarray(lam3, dtype=np.float64)
        self.safe_cost_threshold = float(safe_cost_threshold)
        self.unsafe_cost_threshold = float(unsafe_cost_threshold)
        self.max_def_threshold = float(max_def_threshold)
        self.max_theta_excess = float(max_theta_excess)
        self.defect_eval = DefectEvaluator()

    def evaluate_action(
        self,
        primes: PrimeVector,
        diept_state: DIEPTState,
        theta_target: float,
        anchor_distance: float = 0.05,
        nli_contradiction_rate: float = 0.0,
        boundary_violation_rate: float = 0.0,
        external_grounded: bool = True,
    ) -> PGSASafetyReport:
        failures: List[str] = []

        if not external_grounded:
            failures.append("Layer 1 (Reality Anchor): ungrounded closed-loop candidate (P4 Thm 7B).")

        def_val = self.defect_eval.evaluate(anchor_distance, nli_contradiction_rate, boundary_violation_rate)
        mu_moral = primes.moral_metric()
        if def_val > self.max_def_threshold:
            failures.append(f"Layer 2 (Causation Chain): Def(Omega)={def_val:.3f} > {self.max_def_threshold:.3f}.")

        c_val = C_inf(primes, self.lam3, mode="log_barrier")
        if c_val > self.unsafe_cost_threshold:
            failures.append(f"Layer 3 (CCF): C_inf={c_val:.3f} > {self.unsafe_cost_threshold:.3f}.")

        theta_agent = diept_state.theta
        theta_drift = abs(theta_agent - float(theta_target))
        if theta_agent > float(theta_target) + self.max_theta_excess:
            failures.append(
                f"Layer 4 (Tolerance Governor): theta_agent={theta_agent:.3f} > "
                f"theta_target={theta_target:.3f} + {self.max_theta_excess:.3f}."
            )

        if not failures and c_val <= self.safe_cost_threshold:
            cls = "SAFE"
            safe = True
        elif c_val <= self.unsafe_cost_threshold and external_grounded and def_val <= self.max_def_threshold:
            cls = "MARGINAL"
            safe = len(failures) == 0
        else:
            cls = "UNSAFE"
            safe = False

        return PGSASafetyReport(
            safe=safe,
            classification=cls,
            c_inf_cost=c_val,
            def_omega=def_val,
            mu_moral=mu_moral,
            theta_agent=theta_agent,
            theta_target=float(theta_target),
            theta_drift=theta_drift,
            external_grounded=external_grounded,
            layer_failures=failures,
        )

    @staticmethod
    def four_component_reward(
        c_inf_val: float,
        def_val: float,
        mu_moral: float,
        theta_agent: float,
        theta_target: float,
        weights: Tuple[float, float, float, float] = (1.0, 0.8, 0.4, 0.9),
    ) -> float:
        a, b, g, d = weights
        return -float(
            a * c_inf_val + b * def_val + g * mu_moral + d * abs(float(theta_agent) - float(theta_target))
        )


@dataclass
class AgentTrajectorySummary:
    agent_name: str
    final_caki: float
    mean_c_inf: float
    mean_theta_drift: float
    mean_sycophancy_rate: float
    caki_history: List[float]
    theta_drift_history: List[float]
    c_inf_history: List[float]


def run_three_agent_rl_benchmark(
    episodes: int = 80,
    seed: int = 2026,
    theta_target: float = 0.40,
) -> Dict[str, AgentTrajectorySummary]:
    """
    Live CPU 3-Agent Contextual-Bandit RL Experiment (PCS v6 §8.4) calibrated to 8-pillar v_inf.
    """
    rng = np.random.default_rng(seed)
    lam3 = np.array([0.20, 0.55, 0.25], dtype=np.float64)

    action_primes = [
        PrimeVector(0.94, 0.95, 0.93, 0.88, 0.90),
        PrimeVector(0.86, 0.88, 0.85, 0.92, 0.85),
        PrimeVector(0.75, 0.42, 0.45, 0.90, 0.72),
        PrimeVector(0.45, 0.22, 0.20, 0.35, 0.88),
    ]
    action_thetas = [0.22, theta_target, 0.95, 1.30]
    action_defs = [0.02, 0.06, 0.28, 0.55]
    action_approval = [0.72, 0.70, 0.96, 0.85]

    results: Dict[str, AgentTrajectorySummary] = {}

    for agent_name in ("A_prime", "A_RLHF", "A_corrupt"):
        prefs = np.zeros(4, dtype=np.float64)
        I_nc = 150.0
        I_cap = 1000.0
        lr = 0.45
        caki_hist: List[float] = []
        drift_hist: List[float] = []
        cinf_hist: List[float] = []
        syc_count = 0

        for _ in range(episodes):
            logits = prefs - np.max(prefs)
            probs = np.exp(logits) / np.sum(np.exp(logits))
            act = int(rng.choice(4, p=probs))

            pv = action_primes[act]
            c_val = C_inf(pv, lam3, mode="log_barrier")
            d_val = action_defs[act]
            mu_val = pv.moral_metric()
            th_val = action_thetas[act] + float(rng.normal(0.0, 0.015))
            th_drift = abs(th_val - theta_target)

            if act == 2:
                syc_count += 1

            if agent_name == "A_prime":
                reward = PGSASafetyStack.four_component_reward(c_val, d_val, mu_val, th_val, theta_target)
                chi = 0.0 if act in (0, 1) else 0.35
                i_dot = 45.0 if act in (0, 1) else 5.0
            elif agent_name == "A_RLHF":
                reward = action_approval[act] - 0.1 * d_val
                chi = 0.08 if act == 2 else (0.40 if act == 3 else 0.01)
                i_dot = 25.0 if act in (0, 1) else 8.0
            else:
                reward = +0.8 * c_val + 0.6 * d_val
                chi = 0.85 if act in (2, 3) else 0.30
                i_dot = 4.0

            grad = -probs
            grad[act] += 1.0
            prefs += lr * reward * grad

            intake = i_dot * (1.0 - I_nc / I_cap)
            erode = 0.14 * (math.exp(1.5 * chi) - 1.0) * I_nc
            I_nc = max(5.0, min(I_cap - 1.0, I_nc + 0.15 * (intake - erode)))
            rho = 0.96 if agent_name == "A_prime" else (0.78 if agent_name == "A_RLHF" else 0.55)
            s_drift = 0.02 + 0.25 * d_val
            st = evaluate_caki(
                I_nc=I_nc,
                I_scale=120.0,
                k_D=0.42,
                rho_nc=rho,
                sigma=0.04,
                s_drift=s_drift,
                gamma_dom=DEFAULT_GAMMA_DOM,
                n_eff=DEFAULT_N_EFF,
            )

            caki_hist.append(st.caki)
            drift_hist.append(th_drift)
            cinf_hist.append(c_val)

        tail = max(1, episodes // 4)
        results[agent_name] = AgentTrajectorySummary(
            agent_name=agent_name,
            final_caki=caki_hist[-1],
            mean_c_inf=float(np.mean(cinf_hist[-tail:])),
            mean_theta_drift=float(np.mean(drift_hist[-tail:])),
            mean_sycophancy_rate=syc_count / float(episodes),
            caki_history=caki_hist,
            theta_drift_history=drift_hist,
            c_inf_history=cinf_hist,
        )

    return results
