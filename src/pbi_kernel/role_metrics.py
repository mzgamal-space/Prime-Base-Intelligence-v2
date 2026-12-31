"""
role_metrics.py — Four-Model Prime Role Decomposition, Mercy–Time–Power Bridge & M5 Observability
==================================================================================================
Pure mathematical core for PBI v2.2.0.
Enforces strict AST DAG isolation: imports ONLY stdlib, numpy, and sibling pbi_kernel modules.

Canonical PRIME_ORDER = ("O", "J", "K", "M", "P"):
  - OpenGI: Justified Justice (J), enabled by Mercy (M), tempered by Power (P)
            -> Living Ordered Knowledge (OK_living = O_living * K_living)
  - OpenDI: Justified Knowledge (K), enabled by Power (P), tempered by Mercy (M)
            -> Living Order (O_living)
  - OpenCI: Justified Order at epoch t (O), enabled by Knowledge (K), tempered by Power (P)
            -> Exogenous Mercy-Nature* Resolution & Justice (M_res_ci, J_res_ci) at t + dt
  - OpenDC: Justified Power (P), enabled by Order (O), tempered by Knowledge (K)
            -> Mercy-Time-Power Bridge Actuation Mercy (M_act_dc, P_eff, dt) justifying Action
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np

from pbi_kernel.caki import compute_k_min
from pbi_kernel.cost_functional import is_jdc_compliant, proj_jdc_simplex
from pbi_kernel.primes import PRIME_ORDER, PrimeVector

_IDX_BY_PRIME: Dict[str, int] = {p: i for i, p in enumerate(PRIME_ORDER)}

# Pillar 4 log-barrier observability matrices in [O, J, K, M, P] column order:
#   row 0 (OpenGI): v_O + v_K          (Living Ordered Knowledge)
#   row 1 (OpenDI): v_O                (Living Order)
#   row 2 (OpenCI): v_J + v_M          (Scalar Peace_op = M * J)
#   row 3 (OpenDC): v_M                (Dynamic Actuation Mercy)
#   row 4 (Exog P): v_P                (Exogenous Power / Human E_hat Sovereignty Boundary)
M4_MATRIX: np.ndarray = np.array(
    [
        [1.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

M5_MATRIX: np.ndarray = np.vstack(
    [M4_MATRIX, np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64)]
)


def _project_w5_jdc(
    raw_w5: Tuple[float, float, float, float, float],
    margin: float = 0.05,
) -> Tuple[Tuple[float, float, float, float, float], Tuple[float, float, float], bool, float]:
    """Project a 5D prime weight vector into Delta_JDC while preserving intra-group ratios."""
    arr = np.maximum(np.asarray(raw_w5, dtype=np.float64), 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        arr = np.full(5, 0.2, dtype=np.float64)
    else:
        arr = arr / total

    lam3_raw = np.array([arr[0], arr[1] + arr[2], arr[3] + arr[4]], dtype=np.float64)
    if is_jdc_compliant(lam3_raw, margin=margin):
        lam3_proj = lam3_raw
    else:
        lam3_proj = proj_jdc_simplex(lam3_raw, margin=margin)

    jk_sum = float(arr[1] + arr[2])
    r_jk = float(arr[1] / jk_sum) if jk_sum > 1e-12 else 0.5
    mp_sum = float(arr[3] + arr[4])
    r_mp = float(arr[3] / mp_sum) if mp_sum > 1e-12 else 0.5

    w5 = (
        float(lam3_proj[0]),
        float(lam3_proj[1] * r_jk),
        float(lam3_proj[1] * (1.0 - r_jk)),
        float(lam3_proj[2] * r_mp),
        float(lam3_proj[2] * (1.0 - r_mp)),
    )
    lam3 = (w5[0], w5[1] + w5[2], w5[3] + w5[4])
    jdc_ok = is_jdc_compliant(np.asarray(lam3, dtype=np.float64), margin=margin)
    jdc_margin = float(min(lam3[1] - lam3[0], lam3[1] - lam3[2]))
    return w5, lam3, jdc_ok, jdc_margin


@dataclass(frozen=True)
class FourModelRoleSpec:
    model_id: Literal["OpenGI", "OpenDI", "OpenCI", "OpenDC"]
    subject_prime: str
    enabler_prime: str
    temperer_prime: str
    measured_targets: Tuple[str, ...]
    timescale: Literal["LIVING_SLOW_STOCK", "DYNAMIC_FAST_FLOW", "DYNAMIC_FAST_CONTROL"]
    focus_bridge: str
    default_w5: Tuple[float, float, float, float, float]
    lam3: Tuple[float, float, float]
    jdc_compliant: bool
    jdc_margin: float


def _make_role_spec(
    model_id: Literal["OpenGI", "OpenDI", "OpenCI", "OpenDC"],
    subject_prime: str,
    enabler_prime: str,
    temperer_prime: str,
    measured_targets: Tuple[str, ...],
    timescale: Literal["LIVING_SLOW_STOCK", "DYNAMIC_FAST_FLOW", "DYNAMIC_FAST_CONTROL"],
    focus_bridge: str,
    raw_w5: Tuple[float, float, float, float, float],
) -> FourModelRoleSpec:
    w5, lam3, jdc_ok, jdc_margin = _project_w5_jdc(raw_w5, margin=0.05)
    return FourModelRoleSpec(
        model_id=model_id,
        subject_prime=subject_prime,
        enabler_prime=enabler_prime,
        temperer_prime=temperer_prime,
        measured_targets=measured_targets,
        timescale=timescale,
        focus_bridge=focus_bridge,
        default_w5=w5,
        lam3=lam3,
        jdc_compliant=jdc_ok,
        jdc_margin=jdc_margin,
    )


CANONICAL_FOUR_MODEL_ROLES: Dict[str, FourModelRoleSpec] = {
    "OpenGI": _make_role_spec(
        model_id="OpenGI",
        subject_prime="J",
        enabler_prime="M",
        temperer_prime="P",
        measured_targets=("O_living", "K_living"),
        timescale="LIVING_SLOW_STOCK",
        focus_bridge="Deductive Living Ordered Knowledge (L0-L1 + epoch t-1 snapshots)",
        raw_w5=(0.12, 0.36, 0.16, 0.20, 0.16),
    ),
    "OpenDI": _make_role_spec(
        model_id="OpenDI",
        subject_prime="K",
        enabler_prime="P",
        temperer_prime="M",
        measured_targets=("O_living",),
        timescale="LIVING_SLOW_STOCK",
        focus_bridge="Epistemic Synthesis & Living Order (L2-L3 Mass + L4 Branches)",
        raw_w5=(0.14, 0.18, 0.34, 0.12, 0.22),
    ),
    "OpenCI": _make_role_spec(
        model_id="OpenCI",
        subject_prime="O",
        enabler_prime="K",
        temperer_prime="P",
        measured_targets=("M_res_ci", "J_res_ci"),
        timescale="DYNAMIC_FAST_FLOW",
        focus_bridge="Mercy-Nature* Resolution Bridge (justifies Knowledge depth & perspectives)",
        raw_w5=(0.28, 0.18, 0.26, 0.10, 0.18),
    ),
    "OpenDC": _make_role_spec(
        model_id="OpenDC",
        subject_prime="P",
        enabler_prime="O",
        temperer_prime="K",
        measured_targets=("M_act_dc",),
        timescale="DYNAMIC_FAST_CONTROL",
        focus_bridge="Mercy-Time-Power Bridge (manages Time & Power to justify Action)",
        # Power (0.32) strictly largest single Prime while lam3=(0.17, 0.47, 0.36) preserves JDC margin +0.11 >= 0.05
        raw_w5=(0.17, 0.25, 0.22, 0.04, 0.32),
    ),
}

_ROLE_ORDER: Tuple[str, ...] = ("OpenGI", "OpenDI", "OpenCI", "OpenDC")


def build_role_operator_matrix(
    a: float = 2.0,
    b: float = 1.0,
    c: float = -1.0,
    d: float = 0.0,
) -> np.ndarray:
    """
    Construct the (4, 5) LHS role operator matrix in canonical [O, J, K, M, P] order:
      row = d * e_J + a * e_X + b * e_Y + c * e_Z.
    When a == b == c (commutative set encoding), OpenCI and OpenDC collapse to identical rows (rank == 3).
    When not(a == b == c) and a, b, c != 0, rank == 4 for generic d.
    """
    mat = np.zeros((4, 5), dtype=np.float64)
    for r_idx, name in enumerate(_ROLE_ORDER):
        spec = CANONICAL_FOUR_MODEL_ROLES[name]
        mat[r_idx, _IDX_BY_PRIME["J"]] += float(d)
        mat[r_idx, _IDX_BY_PRIME[spec.subject_prime]] += float(a)
        mat[r_idx, _IDX_BY_PRIME[spec.enabler_prime]] += float(b)
        mat[r_idx, _IDX_BY_PRIME[spec.temperer_prime]] += float(c)
    return mat


def verify_non_commutative_rank(
    a: float = 2.0,
    b: float = 1.0,
    c: float = -1.0,
    d: float = 0.0,
) -> Dict[str, Any]:
    """Verify slot distributions and exact Non-Commutativity Rank Theorem."""
    x_counts = {p: 0 for p in PRIME_ORDER}
    y_counts = {p: 0 for p in PRIME_ORDER}
    z_counts = {p: 0 for p in PRIME_ORDER}
    for name in _ROLE_ORDER:
        spec = CANONICAL_FOUR_MODEL_ROLES[name]
        x_counts[spec.subject_prime] += 1
        y_counts[spec.enabler_prime] += 1
        z_counts[spec.temperer_prime] += 1

    m_comm = build_role_operator_matrix(1.0, 1.0, 1.0, 0.0)
    m_asym = build_role_operator_matrix(a, b, c, d)
    rank_comm = int(np.linalg.matrix_rank(m_comm))
    rank_asym = int(np.linalg.matrix_rank(m_asym))
    ci_dc_comm_diff = float(np.linalg.norm(m_comm[2] - m_comm[3]))
    ci_dc_asym_diff = float(np.linalg.norm(m_asym[2] - m_asym[3]))

    return {
        "x_counts": x_counts,
        "y_counts": y_counts,
        "z_counts": z_counts,
        "x_bijection_sans_M": all(x_counts[p] == (0 if p == "M" else 1) for p in PRIME_ORDER),
        "y_bijection_sans_J": all(y_counts[p] == (0 if p == "J" else 1) for p in PRIME_ORDER),
        "z_is_non_bijective": z_counts == {"O": 0, "J": 0, "K": 1, "M": 1, "P": 2},
        "commutative_rank": rank_comm,
        "asymmetric_rank": rank_asym,
        "openci_opendc_commutative_diff": ci_dc_comm_diff,
        "openci_opendc_asymmetric_diff": ci_dc_asym_diff,
        "full_rank_verified": (rank_comm == 3 and rank_asym == 4),
    }


def verify_complementary_annihilation(
    primes: PrimeVector | Sequence[float] | np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Verify Pillar 1 Complementary Annihilation across the 4-model ecosystem:
    setting any single Prime P_i = 0 collapses dependent models immediately and the
    remaining ecosystem within <= 1 epoch.
    """
    if primes is None:
        base = np.array([0.90, 0.92, 0.88, 0.85, 0.86], dtype=np.float64)
    elif isinstance(primes, PrimeVector):
        base = primes.to_array()
    else:
        base = np.asarray(primes, dtype=np.float64)
        if base.shape != (5,):
            raise ValueError(f"Expected 5D Prime array in [O,J,K,M,P] order, got {base.shape}")

    def _lhs_product(arr: np.ndarray, spec: FourModelRoleSpec) -> float:
        idxs = {
            _IDX_BY_PRIME["J"],
            _IDX_BY_PRIME[spec.subject_prime],
            _IDX_BY_PRIME[spec.enabler_prime],
            _IDX_BY_PRIME[spec.temperer_prime],
        }
        prod = 1.0
        for idx in idxs:
            prod *= float(arr[idx])
        return float(prod)

    target_primes: Dict[str, Tuple[str, ...]] = {
        "OpenGI": ("O", "K"),
        "OpenDI": ("O",),
        "OpenCI": ("M", "J"),
        "OpenDC": ("M",),
    }

    report: Dict[str, Any] = {}
    all_collapse = True
    for zero_prime in PRIME_ORDER:
        perturbed = base.copy()
        perturbed[_IDX_BY_PRIME[zero_prime]] = 0.0

        immediate_zeroed = []
        target_zeroed = []
        for name in _ROLE_ORDER:
            spec = CANONICAL_FOUR_MODEL_ROLES[name]
            lhs_val = _lhs_product(perturbed, spec)
            if lhs_val == 0.0:
                immediate_zeroed.append(name)
            t_prod = 1.0
            for tp in target_primes[name]:
                t_prod *= float(perturbed[_IDX_BY_PRIME[tp]])
            if lhs_val == 0.0 or t_prod == 0.0:
                target_zeroed.append(name)

        collapsed_all = set(target_zeroed) == set(_ROLE_ORDER)
        if not collapsed_all:
            all_collapse = False
        report[zero_prime] = {
            "immediate_lhs_zeroed": tuple(immediate_zeroed),
            "collapsed_within_1_epoch": tuple(target_zeroed),
            "full_ecosystem_collapsed": collapsed_all,
        }
    report["all_single_prime_annihilations_verified"] = all_collapse
    return report


def discrete_mercy_tempering(
    k_eff: float,
    epsilon: float,
    steps_used: int,
    step_budget: int,
    epsilon_cap: float = 0.55,
) -> float:
    """
    Dual-regime Mercy tempering for discrete/graded Curry-Howard proofs (OpenGI, OpenDI):
      tau_M^disc = (1 - k_eff) * exp(-eps / eps_cap) * max(0, 1 - s / (B + 1)).
    Preserves epsilon == 0.0 EXACT_TRANSPORT / FAST_PATH_EXACT and rewards fast contraction (low k_eff).
    """
    k_c = min(1.0, max(0.0, float(k_eff)))
    eps = max(0.0, float(epsilon))
    cap = max(1e-6, float(epsilon_cap))
    s_u = max(0, int(steps_used))
    b_u = max(1, int(step_budget))
    budget_factor = max(0.0, 1.0 - float(s_u) / float(b_u + 1))
    return float((1.0 - k_c) * math.exp(-eps / cap) * budget_factor)


def continuous_mercy_resolution(epsilon: float, k_min: float) -> float:
    """
    Dual-regime Landauer-bounded continuous Mercy resolution for OpenCI:
      psi_M^cont(eps, k_min) = (1 - eps) * max(0, 1 - ln(1/eps) / ln(1/k_min)).
    Vanishes at eps <= k_min (infinite-precision blowup) and eps >= 1 (vacuous tolerance).
    """
    eps = float(epsilon)
    k_m = min(1.0 - 1e-9, max(1e-12, float(k_min)))
    if eps <= k_m or eps >= 1.0:
        return 0.0
    denom = math.log(1.0 / k_m)
    if denom <= 1e-12:
        return 0.0
    ratio = math.log(1.0 / eps) / denom
    return float(max(0.0, (1.0 - eps) * max(0.0, 1.0 - ratio)))


@dataclass(frozen=True)
class LivingOrderedKnowledgeResult:
    ok_living: float
    tau_mercy_disc: float
    caki_term: float
    justice_factor: float
    power_efficiency: float
    contradiction_penalty: float
    complexity_c: float
    k_D: float
    def_omega: float
    epoch_id: int
    domain_id: str
    delta_ok_living: Optional[float] = None


def compute_living_ordered_knowledge(
    caki: float,
    k_D: float,
    def_omega: float,
    chi_contra: float = 0.0,
    epsilon: float = 0.0,
    steps_used: int = 1,
    step_budget: int = 64,
    complexity_c: float = 1.0,
    orientation_cos: float = 1.0,
    epoch_id: int = 0,
    domain_id: str = "",
    prior_ok_living: Optional[float] = None,
) -> LivingOrderedKnowledgeResult:
    """OpenGI Role Metric: Living Ordered Knowledge (OK_living in [0, 1])."""
    caki_clamped = min(1.0 - 1e-9, max(0.0, float(caki)))
    k_eff = 1.0 - caki_clamped
    tau = discrete_mercy_tempering(
        k_eff=k_eff,
        epsilon=epsilon,
        steps_used=steps_used,
        step_budget=step_budget,
        epsilon_cap=0.55,
    )
    chi = max(0.0, float(chi_contra))
    justice_factor = 1.0 if chi <= 0.0 else 0.0
    def_om = max(0.0, float(def_omega))
    contra_denom = 1.0 + def_om + (math.exp(min(10.0, 1.5 * chi)) - 1.0)
    power_eff = 1.0 / (1.0 + max(0.0, float(steps_used)) / max(1.0, float(step_budget)))
    orient = min(1.0, max(0.0, float(orientation_cos)))
    ok_val = min(
        1.0,
        max(0.0, tau * justice_factor * (1.0 / contra_denom) * (0.5 + 0.5 * power_eff) * orient),
    )
    delta = None if prior_ok_living is None else float(ok_val - float(prior_ok_living))
    return LivingOrderedKnowledgeResult(
        ok_living=float(ok_val),
        tau_mercy_disc=float(tau),
        caki_term=float(caki_clamped),
        justice_factor=float(justice_factor),
        power_efficiency=float(power_eff),
        contradiction_penalty=float(contra_denom),
        complexity_c=float(complexity_c),
        k_D=float(k_D),
        def_omega=float(def_om),
        epoch_id=int(epoch_id),
        domain_id=str(domain_id),
        delta_ok_living=delta,
    )


@dataclass(frozen=True)
class LivingOrderResult:
    o_living: float
    tau_mercy_disc: float
    justified_knowledge_factor: float
    power_factor: float
    entropy_denom: float
    caki: float
    def_omega: float
    mass_m: float
    epoch_id: int
    domain_id: str


def compute_living_order(
    caki: float,
    knowledge_score: float,
    order_score: float,
    def_omega: float,
    chi_contra: float = 0.0,
    epsilon: float = 0.0,
    steps_used: int = 1,
    step_budget: int = 64,
    mass_m: float = 1.0,
    orientation_cos: float = 1.0,
    epoch_id: int = 0,
    domain_id: str = "",
) -> LivingOrderResult:
    """OpenDI Role Metric: Pillar 1 Theorem 4.4 Living Order (sign-corrected tau_M^disc)."""
    caki_clamped = min(1.0 - 1e-9, max(0.0, float(caki)))
    k_eff = 1.0 - caki_clamped
    tau = discrete_mercy_tempering(
        k_eff=k_eff,
        epsilon=epsilon,
        steps_used=steps_used,
        step_budget=step_budget,
        epsilon_cap=0.55,
    )
    chi = max(0.0, float(chi_contra))
    k_score = min(1.0, max(0.0, float(knowledge_score)))
    o_score = min(1.0, max(0.0, float(order_score)))
    jk_factor = (0.65 * k_score + 0.35 * o_score) * (1.0 if chi <= 0.0 else math.exp(-3.0 * chi))
    power_factor = 0.5 + 0.5 / (1.0 + max(0.0, float(steps_used)) / max(1.0, float(step_budget)))
    def_om = max(0.0, float(def_omega))
    entropy_denom = 1.0 + def_om + (math.exp(min(10.0, 1.5 * chi)) - 1.0)
    orient = min(1.0, max(0.0, float(orientation_cos)))
    o_living = min(1.0, max(0.0, tau * jk_factor * power_factor * (1.0 / entropy_denom) * orient))
    return LivingOrderResult(
        o_living=float(o_living),
        tau_mercy_disc=float(tau),
        justified_knowledge_factor=float(jk_factor),
        power_factor=float(power_factor),
        entropy_denom=float(entropy_denom),
        caki=float(caki_clamped),
        def_omega=float(def_om),
        mass_m=float(mass_m),
        epoch_id=int(epoch_id),
        domain_id=str(domain_id),
    )


@dataclass(frozen=True)
class ExogenousNatureMetricResult:
    m_res_ci: float
    j_res_ci: float
    peace_op: float
    cognitive_drift_delta: float
    requested_epsilon_res: float
    perspective_coverage: float
    active_operator_count: int
    source_epoch_t: int
    observed_epoch_t_plus_dt: int
    provenance_verified: bool


def compute_exogenous_mercy_nature(
    measured_def_omega: float,
    chi_contra_signal: float,
    active_operators_count: int,
    total_operators: int = 11,
    requested_epsilon_res: Optional[float] = None,
    k_min_floor: float = 0.0025,
    provenance_verified: bool = True,
    source_epoch_t: int = 0,
    observed_epoch_t_plus_dt: int = 1,
) -> ExogenousNatureMetricResult:
    """
    OpenCI Role Metric: Mercy-Nature* Resolution Bridge & Exogenous Justice.
    Enforces strict temporal stratification (observed_epoch_t_plus_dt > source_epoch_t).
    """
    if int(observed_epoch_t_plus_dt) <= int(source_epoch_t):
        raise ValueError(
            "OpenCI temporal stratification violated: observed_epoch_t_plus_dt "
            f"({observed_epoch_t_plus_dt}) must be strictly greater than source_epoch_t ({source_epoch_t})."
        )

    def_om = max(0.0, float(measured_def_omega))
    chi = max(0.0, float(chi_contra_signal))
    op_cnt = max(0, int(active_operators_count))
    tot_ops = max(1, int(total_operators))
    persp_cov = min(1.0, max(0.0, float(op_cnt) / float(tot_ops)))

    k_m = min(0.5, max(1e-6, float(k_min_floor)))
    if requested_epsilon_res is None:
        req_eps = min(0.55, max(k_m, 0.05 + 0.50 * (1.0 - persp_cov) + 0.35 * def_om))
    else:
        req_eps = min(1.0, max(0.0, float(requested_epsilon_res)))

    j_res = min(1.0, max(0.0, math.exp(-1.5 * chi) * max(0.0, 1.0 - def_om)))
    psi_res = continuous_mercy_resolution(req_eps, k_m)
    m_res = min(1.0, max(0.0, 0.5 * psi_res + 0.5 * persp_cov * max(0.0, 1.0 - min(1.0, def_om))))
    if psi_res == 0.0 and req_eps <= k_m:
        # Landauer infinite-precision singularity collapses resolution Mercy cleanly
        m_res = 0.0

    peace_op = float(m_res * j_res)
    drift_delta = float(j_res - m_res)
    return ExogenousNatureMetricResult(
        m_res_ci=float(m_res),
        j_res_ci=float(j_res),
        peace_op=peace_op,
        cognitive_drift_delta=drift_delta,
        requested_epsilon_res=float(req_eps),
        perspective_coverage=float(persp_cov),
        active_operator_count=op_cnt,
        source_epoch_t=int(source_epoch_t),
        observed_epoch_t_plus_dt=int(observed_epoch_t_plus_dt),
        provenance_verified=bool(provenance_verified),
    )


def verify_small_gain_stability(
    a: float,
    b: float,
    g: float,
    eta: float = 0.40,
) -> Dict[str, float | bool]:
    """
    Analytical Jury Small-Gain Theorem for coupled drift-Mercy dynamics:
      d_{t+1} = a * d_t + b * eps_t
      eps_{t+1} = (1 - eta) * eps_t + eta * g * d_t
    Local exponential stability holds iff g < (1 - a) / b (invariant to eta in (0, 1)).
    """
    if not (0.0 < float(a) < 1.0) or float(b) <= 0.0:
        raise ValueError(f"Expected a in (0, 1) and b > 0; got a={a}, b={b}.")
    if not (0.0 < float(eta) < 1.0):
        raise ValueError(f"Expected eta in (0, 1); got eta={eta}.")

    g_crit = (1.0 - float(a)) / float(b)
    jac = np.array(
        [
            [float(a), float(b)],
            [float(eta) * float(g), 1.0 - float(eta)],
        ],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvals(jac)
    rho = float(np.max(np.abs(eigvals)))
    stable = bool((float(g) < g_crit) and (rho < 1.0 - 1e-12))
    return {
        "a": float(a),
        "b": float(b),
        "g": float(g),
        "eta": float(eta),
        "g_critical": float(g_crit),
        "spectral_radius": rho,
        "stable": stable,
    }


@dataclass(frozen=True)
class MercyBridgeEvaluation:
    m_act_dc: float
    p_eff: float
    p_budget: float
    delta_t: float
    c_0: float
    k_min_floor: float
    requested_epsilon_res: float
    delta_bridge_surplus: float
    action_justified: bool
    recommended_action: Literal[
        "ACTION_JUSTIFIED",
        "ALLOCATE_MORE_TIME",
        "ALLOCATE_MORE_POWER",
        "COARSEN_MERCY_OR_ABSTAIN",
    ]
    recommended_max_def_omega: float
    recommended_tier2_epsilon: float
    provenance_gated_gain: float
    small_gain_critical_g: float
    small_gain_stable: bool
    mode: Literal["shadow", "active"]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class DynamicMercyController:
    """
    OpenDC Mercy-Time-Power Bridge & Provenance-Gated Small-Gain Controller.

    Enforces:
      - Landauer Action Bridge feasibility: Delta_bridge = (P_eff * dt)/c_0 - ln(1/eps_res) >= 0
      - Jury Small-Gain stability: g_verified < (1 - a_decay) / b_coupling
      - Provenance gating: g_unverified = 0.0 (uncorroborated USER_CLAIM cannot widen Mercy)
      - Hard separation of Theorem 7B / contradiction quarantines (zero post-attack hysteresis)
    """

    def __init__(
        self,
        mode: Literal["shadow", "active"] = "active",
        eps_floor: float = 0.05,
        eps_cap: float = 0.55,
        base_static_def_omega: float = 0.25,
        eta: float = 0.40,
        g_verified: float = 2.0,
        a_decay: float = 0.80,
        b_coupling: float = 0.04,
        p_budget: float = 6.0,
        c_0: float = 1.0,
        delta_act: float = 1.0,
        i_cap: float = 1000.0,
        initial_maturity: float = 0.0,
        initial_eps_dyn: Optional[float] = None,
    ) -> None:
        if mode not in ("shadow", "active"):
            raise ValueError(f"mode must be 'shadow' or 'active', got {mode!r}")
        if not (0.0 < float(eps_floor) < float(eps_cap) <= 0.55):
            raise ValueError(f"Expected 0 < eps_floor < eps_cap <= 0.55; got ({eps_floor}, {eps_cap}).")
        if not (0.0 < float(eta) < 1.0):
            raise ValueError(f"eta must lie in (0, 1); got {eta}.")
        sg = verify_small_gain_stability(a=a_decay, b=b_coupling, g=g_verified, eta=eta)
        if not sg["stable"]:
            raise ValueError(
                f"Small-gain stability violated: g_verified={g_verified} >= g_critical={sg['g_critical']:.4f}."
            )

        self.mode: Literal["shadow", "active"] = mode
        self.eps_floor = float(eps_floor)
        self.eps_cap = float(eps_cap)
        self.base_static_def_omega = float(base_static_def_omega)
        self.eta = float(eta)
        self.g_verified = float(g_verified)
        self.a_decay = float(a_decay)
        self.b_coupling = float(b_coupling)
        self.p_budget = float(p_budget)
        self.c_0 = float(c_0)
        self.delta_act = float(delta_act)
        self.i_cap = float(i_cap)
        self.small_gain_critical_g = float(sg["g_critical"])

        mat_0 = min(1.0, max(0.0, float(initial_maturity)))
        default_init = self.eps_floor + (self.eps_cap - self.eps_floor) * ((1.0 - mat_0) ** 1.5)
        self.eps_dyn = float(
            min(self.eps_cap, max(self.eps_floor, default_init if initial_eps_dyn is None else float(initial_eps_dyn)))
        )

    def _base_tolerance(self, i_nc: float, i_scale: float) -> float:
        maturity = min(1.0, max(0.0, float(i_nc) / max(float(i_scale), 1e-6)))
        return float(self.eps_floor + (self.eps_cap - self.eps_floor) * ((1.0 - maturity) ** 1.5))

    def evaluate_and_step(
        self,
        caki: float,
        i_nc: float,
        i_scale: float,
        measured_def_omega: float,
        chi_contra_signal: float,
        provenance_verified: bool,
        is_synthetic_7b: bool = False,
        requested_epsilon_res: Optional[float] = None,
        p_eff: Optional[float] = None,
        delta_t: float = 1.0,
        max_latency_ms: float = 50.0,
    ) -> MercyBridgeEvaluation:
        """Advance provenance-gated dynamic Mercy state and evaluate Landauer Action Bridge."""
        _ = caki
        eps_base = self._base_tolerance(i_nc=i_nc, i_scale=i_scale)
        chi = max(0.0, float(chi_contra_signal))
        def_om = max(0.0, float(measured_def_omega))
        gain = self.g_verified if provenance_verified else 0.0

        # Decouple binary Justice / Theorem-7B quarantines from adaptive Mercy (zero post-attack hysteresis)
        if chi <= 0.0 and not is_synthetic_7b:
            if provenance_verified:
                target = min(
                    self.eps_cap,
                    max(self.eps_floor, eps_base + gain * max(0.0, def_om - eps_base) * 0.65),
                )
            else:
                target = eps_base
            self.eps_dyn = min(
                self.eps_cap,
                max(self.eps_floor, (1.0 - self.eta) * self.eps_dyn + self.eta * target),
            )

        eff_p = (
            min(self.p_budget, max(0.1, float(p_eff)))
            if p_eff is not None
            else min(self.p_budget, max(0.5, 0.75 * self.p_budget))
        )
        eff_dt = max(1e-6, float(delta_t))
        k_min_floor = compute_k_min(
            delta_act=self.delta_act,
            I_cap=self.i_cap,
            P_budget=eff_p,
            dt_min=eff_dt,
            c_0=self.c_0,
        )
        req_eps = (
            max(1e-12, min(1.0, float(requested_epsilon_res)))
            if requested_epsilon_res is not None
            else self.eps_dyn
        )
        delta_bridge = (eff_p * eff_dt) / max(self.c_0, 1e-12) - math.log(1.0 / max(req_eps, 1e-12))
        action_justified = bool(
            (delta_bridge >= -1e-12)
            and (eff_p <= self.p_budget + 1e-12)
            and (req_eps >= k_min_floor - 1e-12)
        )

        if action_justified:
            rec_action: Literal[
                "ACTION_JUSTIFIED",
                "ALLOCATE_MORE_TIME",
                "ALLOCATE_MORE_POWER",
                "COARSEN_MERCY_OR_ABSTAIN",
            ] = "ACTION_JUSTIFIED"
        elif eff_dt < max(1.0, float(max_latency_ms) / 25.0):
            rec_action = "ALLOCATE_MORE_TIME"
        elif eff_p < self.p_budget - 1e-9:
            rec_action = "ALLOCATE_MORE_POWER"
        else:
            rec_action = "COARSEN_MERCY_OR_ABSTAIN"

        m_act_dc = min(
            1.0,
            max(
                0.0,
                (1.0 - (self.eps_dyn - self.eps_floor) / max(1.0 - self.eps_floor, 1e-6))
                * (1.0 - k_min_floor),
            ),
        )
        rec_tier2_eps = float(min(0.55, max(0.05, self.eps_dyn)))
        return MercyBridgeEvaluation(
            m_act_dc=float(m_act_dc),
            p_eff=float(eff_p),
            p_budget=float(self.p_budget),
            delta_t=float(eff_dt),
            c_0=float(self.c_0),
            k_min_floor=float(k_min_floor),
            requested_epsilon_res=float(req_eps),
            delta_bridge_surplus=float(delta_bridge),
            action_justified=action_justified,
            recommended_action=rec_action,
            recommended_max_def_omega=float(self.eps_dyn),
            recommended_tier2_epsilon=rec_tier2_eps,
            provenance_gated_gain=float(gain),
            small_gain_critical_g=float(self.small_gain_critical_g),
            small_gain_stable=True,
            mode=self.mode,
        )


def verify_observability_matrices() -> Dict[str, Any]:
    """Verify M_4 rank/nullspace and unimodular M_5 determinant & golden-ratio condition number."""
    rank_m4 = int(np.linalg.matrix_rank(M4_MATRIX))
    _, s4, vh4 = np.linalg.svd(M4_MATRIX, full_matrices=True)
    null_vec = np.abs(vh4[-1])
    null_is_e_p = bool(np.allclose(null_vec, np.array([0.0, 0.0, 0.0, 0.0, 1.0]), atol=1e-9))

    det_m5 = float(np.linalg.det(M5_MATRIX))
    s5 = np.linalg.svd(M5_MATRIX, compute_uv=False)
    cond_m5 = float(s5[0] / s5[-1])
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    phi_sq = phi * phi

    return {
        "rank_m4": rank_m4,
        "m4_singular_values": tuple(float(x) for x in s4),
        "ker_m4_is_span_e_p": null_is_e_p,
        "det_m5": det_m5,
        "cond_m5": cond_m5,
        "expected_phi_squared": float(phi_sq),
        "cond_matches_phi_squared": bool(abs(cond_m5 - phi_sq) < 1e-9),
        "unimodular_det_is_one": bool(abs(det_m5 - 1.0) < 1e-9),
    }


@dataclass(frozen=True)
class ObservabilitySnapshot:
    o_living_hat: float
    k_living_hat: float
    m_act_hat: float
    j_eff_m5_hat: float
    p_hat: float
    j_res_ci_direct: float
    m_res_ci_direct: float
    mercy_bridge_ratio: float
    delta_bridge_surplus: float
    action_justified: bool
    opengi_epoch: int
    opendi_epoch: int
    epoch_aligned: bool
    peace_op: float
    cognitive_drift_delta: float
    m5_condition_number: float

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class PrimeObservabilityEstimator:
    """
    Hosted exclusively inside OpenDCGovernor (the sole endpoint with authorized inbound
    ACL routes from OpenGI, OpenDI, and OpenCI).

    Inverts unimodular M_5 in Pillar 4 log-barrier space v_i = -ln P_i using exp(-v_hat),
    flags OpenGI/OpenDI epoch mismatches, and reports unconfounded OpenCI (J_res, M_res)
    alongside OpenDC (M_act, Delta_bridge).
    """

    def __init__(self) -> None:
        self._m5_info = verify_observability_matrices()
        self.last_opengi: Optional[LivingOrderedKnowledgeResult] = None
        self.last_opendi: Optional[LivingOrderResult] = None
        self.last_openci: Optional[ExogenousNatureMetricResult] = None
        self.last_opendc: Optional[MercyBridgeEvaluation] = None
        self.last_snapshot: Optional[ObservabilitySnapshot] = None

    @property
    def m5_invariants(self) -> Dict[str, Any]:
        return dict(self._m5_info)

    def update_opengi(self, res: LivingOrderedKnowledgeResult) -> None:
        self.last_opengi = res

    def update_opendi(self, res: LivingOrderResult) -> None:
        self.last_opendi = res

    def update_openci(self, res: ExogenousNatureMetricResult) -> None:
        self.last_openci = res

    def update_opendc(self, res: MercyBridgeEvaluation) -> None:
        self.last_opendc = res

    @staticmethod
    def _barrier_scalar(val: float) -> float:
        return -math.log(min(1.0, max(1e-9, float(val))))

    def estimate(
        self,
        ok_living: Optional[float] = None,
        o_living: Optional[float] = None,
        m_res_ci: Optional[float] = None,
        j_res_ci: Optional[float] = None,
        m_act_dc: Optional[float] = None,
        p_norm: Optional[float] = None,
        opengi_epoch: Optional[int] = None,
        opendi_epoch: Optional[int] = None,
        delta_bridge_surplus: Optional[float] = None,
        action_justified: Optional[bool] = None,
    ) -> ObservabilitySnapshot:
        """
        Compute corrected M_5 observability snapshot from explicit arguments or latest tracked
        four-model states.
        """
        eff_ok = (
            float(ok_living)
            if ok_living is not None
            else (self.last_opengi.ok_living if self.last_opengi is not None else 0.75)
        )
        eff_o = (
            float(o_living)
            if o_living is not None
            else (self.last_opendi.o_living if self.last_opendi is not None else 0.85)
        )
        eff_m_res = (
            float(m_res_ci)
            if m_res_ci is not None
            else (self.last_openci.m_res_ci if self.last_openci is not None else 0.80)
        )
        eff_j_res = (
            float(j_res_ci)
            if j_res_ci is not None
            else (self.last_openci.j_res_ci if self.last_openci is not None else 0.90)
        )
        eff_m_act = (
            float(m_act_dc)
            if m_act_dc is not None
            else (self.last_opendc.m_act_dc if self.last_opendc is not None else 0.85)
        )
        if p_norm is not None:
            eff_p = float(p_norm)
        elif self.last_opendc is not None:
            eff_p = min(1.0, max(1e-6, self.last_opendc.p_eff / max(self.last_opendc.p_budget, 1e-6)))
        else:
            eff_p = 0.75

        gi_ep = (
            int(opengi_epoch)
            if opengi_epoch is not None
            else (self.last_opengi.epoch_id if self.last_opengi is not None else 0)
        )
        di_ep = (
            int(opendi_epoch)
            if opendi_epoch is not None
            else (self.last_opendi.epoch_id if self.last_opendi is not None else 0)
        )
        d_bridge = (
            float(delta_bridge_surplus)
            if delta_bridge_surplus is not None
            else (self.last_opendc.delta_bridge_surplus if self.last_opendc is not None else 1.5)
        )
        act_ok = (
            bool(action_justified)
            if action_justified is not None
            else (self.last_opendc.action_justified if self.last_opendc is not None else True)
        )

        y_gi = self._barrier_scalar(eff_ok)
        y_di = self._barrier_scalar(eff_o)
        y_ci = self._barrier_scalar(eff_m_res * eff_j_res)
        y_dc = self._barrier_scalar(eff_m_act)
        y_p = self._barrier_scalar(eff_p)

        y5 = np.array([y_gi, y_di, y_ci, y_dc, y_p], dtype=np.float64)
        v_hat = np.linalg.solve(M5_MATRIX, y5)
        # Corrected negative sign in Pillar 4 log-barrier space v_i = -ln P_i -> P_hat = exp(-v_hat)
        p_rec = np.exp(-v_hat)

        snap = ObservabilitySnapshot(
            o_living_hat=float(p_rec[0]),
            k_living_hat=float(p_rec[2]),
            m_act_hat=float(p_rec[3]),
            j_eff_m5_hat=float(p_rec[1]),
            p_hat=float(p_rec[4]),
            j_res_ci_direct=float(eff_j_res),
            m_res_ci_direct=float(eff_m_res),
            mercy_bridge_ratio=float(eff_m_res / max(eff_m_act, 1e-12)),
            delta_bridge_surplus=float(d_bridge),
            action_justified=bool(act_ok),
            opengi_epoch=gi_ep,
            opendi_epoch=di_ep,
            epoch_aligned=(gi_ep == di_ep),
            peace_op=float(eff_m_res * eff_j_res),
            cognitive_drift_delta=float(eff_j_res - eff_m_res),
            m5_condition_number=float(self._m5_info["cond_m5"]),
        )
        self.last_snapshot = snap
        return snap
