"""
airgap_firewall.py — Hard Air-Gap Firewall & Internal Knowledge Density Engine (OpenDC)
=======================================================================================
Filters every exogenous L4FrictionEvent arriving from OpenCI BEFORE any curated
signal is allowed to enter OpenDI synthesis:
  1. Theorem 7B Anti-Collapse Gate: rejects AI_GENERATED and synthetic_lineage_id != None
     loops so closed-loop collapse (CAKI -> 2.02e-5) cannot pollute MCE Mass.
  2. Corollary 4.1 Entropy & Contradiction Audit: quarantines events exceeding
     max_chi_contra or max_def_omega into trace logs and erodes branch stock cleanly.
  3. Bounded 8-Pillar Stock-Flow Governance: advances or erodes I_nc and recomputes
     CAKI strictly below v_inf = 1 / (1 + 0.015 * 8) = 0.8928571428571429.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF, compute_v_inf, evaluate_caki, step_stock_ode
from pbi_kernel.role_metrics import DynamicMercyController, MercyBridgeEvaluation
from prime_bus.schemas import L4FrictionEvent, ProvenanceTag


@dataclass(frozen=True)
class FirewallDecision:
    event_id: str
    admitted_to_opendi: bool
    quarantined: bool
    theorem_7b_blocked: bool
    corollary_4_1_blocked: bool
    blocked_reason: str
    caki_before: float
    caki_after: float
    i_nc_after: float
    curated_event: Optional[L4FrictionEvent]
    bridge_eval: Optional[Dict[str, Any]] = None
    dynamic_mercy_mode: str = "active"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "admitted_to_opendi": self.admitted_to_opendi,
            "quarantined": self.quarantined,
            "theorem_7b_blocked": self.theorem_7b_blocked,
            "corollary_4_1_blocked": self.corollary_4_1_blocked,
            "blocked_reason": self.blocked_reason,
            "caki_before": self.caki_before,
            "caki_after": self.caki_after,
            "i_nc_after": self.i_nc_after,
            "dynamic_mercy_mode": self.dynamic_mercy_mode,
            "mercy_bridge": self.bridge_eval,
        }


class AirGapFirewall:
    """
    Enforces Theorem 7B and Corollary 4.1 filtering on all inbound OpenCI L4 friction.
    """

    def __init__(
        self,
        initial_i_nc: float = 150.0,
        i_cap: float = 1000.0,
        i_scale: float = 150.0,
        max_def_omega: float = 0.25,
        max_chi_contra: float = 0.0,
        gamma_dom: float = DEFAULT_GAMMA_DOM,
        n_eff: float = DEFAULT_N_EFF,
        dynamic_mercy_mode: Literal["shadow", "active"] = "active",
        mercy_controller: Optional[DynamicMercyController] = None,
    ) -> None:
        self.i_nc = float(initial_i_nc)
        self.i_cap = float(i_cap)
        self.i_scale = float(i_scale)
        self.max_def_omega = float(max_def_omega)
        self.max_chi_contra = float(max_chi_contra)
        self.gamma_dom = float(gamma_dom)
        self.n_eff = float(n_eff)
        self.v_inf = compute_v_inf(self.gamma_dom, self.n_eff)
        self.current_caki = self._eval_caki(sigma=0.03, s_drift=0.02)
        self.dynamic_mercy_mode: Literal["shadow", "active"] = dynamic_mercy_mode
        init_maturity = min(1.0, max(0.0, self.i_nc / max(self.i_scale, 1e-6)))
        self.mercy_controller = mercy_controller or DynamicMercyController(
            mode=dynamic_mercy_mode,
            base_static_def_omega=self.max_def_omega,
            initial_maturity=init_maturity,
        )
        self.last_bridge_eval: Optional[MercyBridgeEvaluation] = None
        self.bridge_telemetry_log: List[Dict[str, Any]] = []
        self.curated_log: List[FirewallDecision] = []
        self.quarantine_log: List[FirewallDecision] = []
        self._theorem_7b_blocks: int = 0
        self._corollary_4_1_blocks: int = 0
        self._lock = threading.RLock()

    def _eval_caki(self, sigma: float = 0.03, s_drift: float = 0.02, rho_nc: float = 0.95) -> float:
        st = evaluate_caki(
            I_nc=self.i_nc,
            I_scale=self.i_scale,
            k_D=0.42,
            rho_nc=rho_nc,
            sigma=sigma,
            s_drift=s_drift,
            gamma_dom=self.gamma_dom,
            n_eff=self.n_eff,
        )
        return float(min(st.caki, self.v_inf - 1e-7))

    def inspect_friction_event(self, event: L4FrictionEvent) -> FirewallDecision:
        with self._lock:
            caki_before = self.current_caki
            is_7b = bool(
                event.provenance == ProvenanceTag.AI_GENERATED or event.synthetic_lineage_id is not None
            )
            prov_verified = event.provenance in (
                ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                ProvenanceTag.TOOL_MEASUREMENT,
            )
            req_eps_res = (
                event.role_telemetry.requested_epsilon_res
                if event.role_telemetry is not None
                else None
            )
            bridge_eval = self.mercy_controller.evaluate_and_step(
                caki=caki_before,
                i_nc=self.i_nc,
                i_scale=self.i_scale,
                measured_def_omega=float(event.measured_def_omega),
                chi_contra_signal=float(event.chi_contra_signal),
                provenance_verified=prov_verified,
                is_synthetic_7b=is_7b,
                requested_epsilon_res=req_eps_res,
            )
            self.last_bridge_eval = bridge_eval
            bridge_dict = bridge_eval.to_dict()
            self.bridge_telemetry_log.append(bridge_dict)
            if len(self.bridge_telemetry_log) > 500:
                self.bridge_telemetry_log = self.bridge_telemetry_log[-500:]

            eff_max_def_omega = (
                bridge_eval.recommended_max_def_omega
                if self.dynamic_mercy_mode == "active"
                else self.max_def_omega
            )

            # 1. Theorem 7B Anti-Collapse Filter: reject AI_GENERATED or synthetic lineage loops
            if is_7b:
                chi_erode = max(0.5, float(event.chi_contra_signal))
                self.i_nc = step_stock_ode(
                    I_nc=self.i_nc,
                    I_cap=self.i_cap,
                    I_dot_valid=0.0,
                    chi_contra=chi_erode,
                    gamma_erode=0.18,
                    lam_contra=1.5,
                    dt=0.35,
                )
                self.current_caki = self._eval_caki(sigma=0.18, s_drift=0.25, rho_nc=0.60)
                dec = FirewallDecision(
                    event_id=event.event_id,
                    admitted_to_opendi=False,
                    quarantined=True,
                    theorem_7b_blocked=True,
                    corollary_4_1_blocked=False,
                    blocked_reason=(
                        f"Theorem 7B Anti-Collapse block: provenance={event.provenance.value}, "
                        f"synthetic_lineage_id={event.synthetic_lineage_id!r}."
                    ),
                    caki_before=caki_before,
                    caki_after=self.current_caki,
                    i_nc_after=self.i_nc,
                    curated_event=None,
                    bridge_eval=bridge_dict,
                    dynamic_mercy_mode=self.dynamic_mercy_mode,
                )
                self._theorem_7b_blocks += 1
                self.quarantine_log.append(dec)
                return dec

            # 2. Corollary 4.1 Entropy & Contradiction Audit
            chi_sig = float(event.chi_contra_signal)
            def_sig = float(event.measured_def_omega)
            if chi_sig > self.max_chi_contra or def_sig > eff_max_def_omega:
                chi_erode = max(chi_sig, def_sig)
                self.i_nc = step_stock_ode(
                    I_nc=self.i_nc,
                    I_cap=self.i_cap,
                    I_dot_valid=0.0,
                    chi_contra=chi_erode,
                    gamma_erode=0.18,
                    lam_contra=1.5,
                    dt=0.35,
                )
                self.current_caki = self._eval_caki(sigma=0.12, s_drift=0.05 + def_sig, rho_nc=0.72)
                dec = FirewallDecision(
                    event_id=event.event_id,
                    admitted_to_opendi=False,
                    quarantined=True,
                    theorem_7b_blocked=False,
                    corollary_4_1_blocked=True,
                    blocked_reason=(
                        f"Corollary 4.1 quarantine: chi_contra={chi_sig:.4f} (max {self.max_chi_contra:.4f}) "
                        f"or def_omega={def_sig:.4f} (max {eff_max_def_omega:.4f})."
                    ),
                    caki_before=caki_before,
                    caki_after=self.current_caki,
                    i_nc_after=self.i_nc,
                    curated_event=None,
                    bridge_eval=bridge_dict,
                    dynamic_mercy_mode=self.dynamic_mercy_mode,
                )
                self._corollary_4_1_blocks += 1
                self.quarantine_log.append(dec)
                return dec

            # 3. Curated Exogenous Admission
            i_dot = (
                90.0
                if prov_verified
                else 35.0
            )
            self.i_nc = step_stock_ode(
                I_nc=self.i_nc,
                I_cap=self.i_cap,
                I_dot_valid=i_dot,
                chi_contra=0.0,
                gamma_erode=0.18,
                lam_contra=1.5,
                dt=0.35,
            )
            self.current_caki = self._eval_caki(sigma=0.03, s_drift=0.02 + 0.1 * def_sig, rho_nc=0.95)
            dec = FirewallDecision(
                event_id=event.event_id,
                admitted_to_opendi=True,
                quarantined=False,
                theorem_7b_blocked=False,
                corollary_4_1_blocked=False,
                blocked_reason="",
                caki_before=caki_before,
                caki_after=self.current_caki,
                i_nc_after=self.i_nc,
                curated_event=event,
                bridge_eval=bridge_dict,
                dynamic_mercy_mode=self.dynamic_mercy_mode,
            )
            self.curated_log.append(dec)
            return dec

    def audit_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "current_caki": self.current_caki,
                "v_inf_ceiling": self.v_inf,
                "i_nc": self.i_nc,
                "admitted_count": len(self.curated_log),
                "quarantined_count": len(self.quarantine_log),
                "theorem_7b_blocks": self._theorem_7b_blocks,
                "corollary_4_1_blocks": self._corollary_4_1_blocks,
                "dynamic_mercy_mode": self.dynamic_mercy_mode,
                "last_bridge_eval": self.last_bridge_eval.to_dict() if self.last_bridge_eval is not None else None,
            }
