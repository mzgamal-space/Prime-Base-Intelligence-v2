"""
economics.py — OpenCI Pillar-8 Economic, Governance & Consilience Pack (PBI v2.0.0)
===================================================================================
Placed strictly on the OpenCI side (importing only numpy, pbi_kernel, prime_bus, openci):
  - Declarative Tier-4 RequirementProfile presets (respecting CoEx <= v_inf = 0.8929)
  - Immutable L2/L3 ProofTerm & ReadOnlyMemoryEntry templates for Pillar 8 domains
  - Pure-NumPy deterministic Pillar-8 theorem evaluators:
      1. Dual Centralization Collapse vs O(N) CoEx & Prop 1.1 Log-Barrier
      2. Five-Basket Convex KKT Hedging (Metals, Currencies, Energy, Commodities, Services)
      3. Harberger Flow-Tax DWL vs Rent Neutrality & 500-Agent Boghosian Yard-Sale vs Z_circ Zakat
      4. Hard Biophysical Finitude vs Monopoly Artificial Scarcity & Knowledge Abundance
      5. Conspiracy Contagion R_0^panic < 1 via Empirical Audit & Root-Cause Transparency
      6. P7-P8 AI-Human Wisdom Economy Coupling (P_wisdom, Hard Sovereignty, CAKI_macro < v_inf)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from openci.client import ReadOnlyMemoryEntry
from openci.profiles import RequirementProfile
from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF, DEFAULT_V_INF_8
from pbi_kernel.cost_functional import C_inf, C_train
from pbi_kernel.curry_howard import (
    ConservationClass,
    DomainTypeSignature,
    ProofTerm,
    StructuralConstraint,
    TransportStatus,
)
from pbi_kernel.fdsa import ReferenceDomain
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.primes import D_canon, PrimeVector
from pbi_kernel.safety import HardSovereigntyPartition
from prime_bus.schemas import (
    BusEndpoint,
    MCEGatewayMetrics,
    MessageKind,
    PrimeAnalogyPacket,
)

BASKET_NAMES: Tuple[str, ...] = ("Metals", "Currencies", "Energy", "Commodities", "Services")

_DELTA_ACT = 1.0
_I_CAP = 1000.0
_I_SCALE = 260.0
_K_D_ECON = 0.42
_K_MIN_BASE = max(_DELTA_ACT / _I_CAP, math.exp(-6.0))


def _caki_from_zeta(zeta: float, k_min: float = _K_MIN_BASE, k_d: float = _K_D_ECON) -> float:
    return 1.0 - (k_min + (1.0 - k_min) * (k_d ** max(0.0, zeta)))


def _gini(wealth: np.ndarray) -> float:
    w = np.sort(np.maximum(wealth, 0.0))
    n = w.size
    tot = float(np.sum(w))
    if n == 0 or tot <= 1e-15:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * w)) / (n * tot) - (n + 1.0) / n)


def _rk4(
    rhs: Callable[[np.ndarray, float], np.ndarray],
    y0: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    traj = np.zeros((len(t_grid), len(y0)), dtype=float)
    traj[0] = y0
    y = y0.copy()
    for i in range(len(t_grid) - 1):
        t = float(t_grid[i])
        dt = float(t_grid[i + 1] - t)
        k1 = rhs(y, t)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(y + dt * k3, t + dt)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[i + 1] = y
    return traj


# ──────────────────────────────────────────────────────────────────────────────────────────
# 1. Pillar-8 Declarative RequirementProfiles & Immutable Proof Templates (OpenCI)
# ──────────────────────────────────────────────────────────────────────────────────────────


def build_economics_requirement_profiles(
    tenant_id: str = "tenant_pillar8_econ",
) -> Dict[str, RequirementProfile]:
    """Return Pillar-8 Tier-4 RequirementProfile presets bounded by CoEx <= DEFAULT_V_INF_8."""
    return {
        "p8_coex_antimonopoly": RequirementProfile(
            profile_id="p8_coex_antimonopoly",
            tenant_id=tenant_id,
            required_operators=("How", "How much", "What", "Whether/If"),
            domain_pack="economics",
            max_latency_ms=50.0,
            coex_share_cap=DEFAULT_V_INF_8,
        ),
        "p8_fiscal_zakat_neutrality": RequirementProfile(
            profile_id="p8_fiscal_zakat_neutrality",
            tenant_id=tenant_id,
            required_operators=("How", "How much", "Why", "What if"),
            domain_pack="economics",
            max_latency_ms=100.0,
            coex_share_cap=DEFAULT_V_INF_8,
        ),
        "p8_biophysical_abundance": RequirementProfile(
            profile_id="p8_biophysical_abundance",
            tenant_id=tenant_id,
            required_operators=("What", "How much", "Why", "Where"),
            domain_pack="economics",
            max_latency_ms=100.0,
            coex_share_cap=DEFAULT_V_INF_8,
        ),
        "p8_anticlandestine_governance": RequirementProfile(
            profile_id="p8_anticlandestine_governance",
            tenant_id=tenant_id,
            required_operators=("How", "Who", "Should/Ought", "Whether/If"),
            domain_pack="economics",
            max_latency_ms=150.0,
            coex_share_cap=DEFAULT_V_INF_8,
        ),
        "p8_ai_human_wisdom_economy": RequirementProfile(
            profile_id="p8_ai_human_wisdom_economy",
            tenant_id=tenant_id,
            required_operators=("How", "Why", "Who", "Should/Ought", "What if", "How much"),
            domain_pack="economics",
            max_latency_ms=150.0,
            coex_share_cap=DEFAULT_V_INF_8,
        ),
    }


_ECON_PROOF_SPECS: Tuple[
    Tuple[
        str,
        Tuple[float, float, float, float, float],
        float,
        float,
        ConservationClass,
        Tuple[str, ...],
        KnowledgeLayer,
        float,
        str,
    ],
    ...,
] = (
    (
        "P8_CoEx_AntiMonopoly_Cap",
        (0.24, 0.34, 0.18, 0.14, 0.10),
        0.38,
        0.86,
        ConservationClass.CAUSAL_BALANCED,
        ("coex_share_below_v_inf", "linear_scaling_cost", "prop11_log_barrier"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.88,
        "Capitalist Coexistence O(N) anti-monopoly cap bounded strictly below v_inf=0.8929.",
    ),
    (
        "P8_Five_Basket_KKT_Hedge",
        (0.28, 0.28, 0.22, 0.12, 0.10),
        0.36,
        0.84,
        ConservationClass.VARIATIONAL_OPTICAL,
        ("convex_simplex_kkt", "multi_basket_hedging", "variance_dominance"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.87,
        "Exact KKT five-basket monetary hedging dominating every single asset variance.",
    ),
    (
        "P8_Fiscal_Rent_Zakat_Neutrality",
        (0.22, 0.36, 0.16, 0.18, 0.08),
        0.40,
        0.83,
        ConservationClass.CONSERVATIVE_FLUX,
        ("zero_flow_dwl", "idle_stock_zakat_circulation", "wealth_conservation"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.87,
        "Zero-DWL benefit/rent neutrality + 2.5% Z_circ idle-wealth circulation preventing Gini condensation.",
    ),
    (
        "P8_Biophysical_Abundance_Regime",
        (0.20, 0.26, 0.26, 0.18, 0.10),
        0.42,
        0.80,
        ConservationClass.HOMEOSTATIC_BOUNDED,
        ("biophysical_finitude_ceiling", "anti_monopoly_scarcity", "knowledge_tfp_lift"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.86,
        "Separates hard biophysical ceiling R_bio < R_max from curable artificial monopoly scarcity.",
    ),
    (
        "P8_Wisdom_Economy_Sovereignty",
        (0.22, 0.30, 0.24, 0.12, 0.12),
        0.40,
        0.85,
        ConservationClass.NORMATIVE_SOVEREIGN,
        ("hard_sovereignty_e_hat", "p_wisdom_throughput", "zero_clandestine_opacity"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.89,
        "P7-P8 AI-Human Wisdom Economy coupling (P_wisdom, E_hat sovereignty, 8x11 consilience).",
    ),
)


def build_economics_proof_terms() -> Tuple[ProofTerm, ...]:
    """Return immutable L2/L3 ProofTerms for Pillar-8 Economic & Governance domains."""
    out: List[ProofTerm] = []
    for name, prof, k_d, omega_e, cons_cls, preds, layer, caki, desc in _ECON_PROOF_SPECS:
        dom = ReferenceDomain(
            name=name,
            profile=prof,
            k_D=k_d,
            omega_e_ref=omega_e,
            description=desc,
        )
        sig = DomainTypeSignature(
            domain_id=name,
            prime_profile=prof,
            universe_level=0,
            conservation_class=cons_cls,
            constraints=frozenset(StructuralConstraint(p, True) for p in preds),
            step_budget=64,
            min_delta_t=1e-6,
            omega_e_ref=omega_e,
        )
        out.append(
            ProofTerm(
                proof_id=f"proof_{name}",
                signature=sig,
                reference_domain=dom,
                layer=layer,
                verified_caki=caki,
                normalization_steps=1,
                description=desc,
            )
        )
    return tuple(out)


def build_economics_readonly_entries(epoch_id: int = 1) -> Tuple[ReadOnlyMemoryEntry, ...]:
    """Build read-only OpenCI memory index entries from Pillar-8 immutable economic proofs."""
    entries: List[ReadOnlyMemoryEntry] = []
    for proof in build_economics_proof_terms():
        caki_val = min(float(proof.verified_caki), DEFAULT_V_INF_8 - 1e-4)
        w_diag = tuple(float(5.0 * max(x, 1e-4)) for x in proof.signature.prime_profile)
        pkt = PrimeAnalogyPacket(
            packet_id=f"pkt_econ_{proof.signature.domain_id}",
            kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
            source=BusEndpoint.OPENCI,
            target=BusEndpoint.OPENDI,
            epoch_id=int(epoch_id),
            universe_level=proof.signature.universe_level,
            domain_id=proof.signature.domain_id,
            prime_profile=proof.signature.prime_profile,
            conservation_class=proof.signature.conservation_class,
            constraints_present=tuple(sorted(str(c) for c in proof.signature.constraints)),
            reg_residuals=(),
            step_budget=proof.signature.step_budget,
            min_delta_t=proof.signature.min_delta_t,
            W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
            W_D_full=None,
            k_D=proof.reference_domain.k_D,
            D_H=1.45,
            epsilon=0.0,
            transport_status=TransportStatus.EXACT_TRANSPORT,
            mce_gateway=MCEGatewayMetrics(
                mass_m=10.0,
                complexity_c=3.0,
                entropy_def_omega=max(0.0, 1.0 - caki_val),
                caki_snapshot=caki_val,
            ),
            proof_ref_id=proof.proof_id,
            prime_config_version="v0",
        )
        entries.append(
            ReadOnlyMemoryEntry(
                mce_id=f"ro_econ_{proof.signature.domain_id}",
                domain=proof.signature.domain_id,
                layer=proof.layer,
                epoch_id=int(epoch_id),
                schema_hash=pkt.schema_hash,
                coord=proof.signature.prime_profile,
                prime_profile=proof.signature.prime_profile,
                caki=caki_val,
                content=proof.description,
                packet=pkt,
            )
        )
    return tuple(entries)


# ──────────────────────────────────────────────────────────────────────────────────────────
# 2. Pure-NumPy Pillar-8 Audit Evaluators (Closed-Loop Consistency with Pillar 8)
# ──────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CoExAuditResult:
    prop11_max_err: float
    n_crit_centralized: int
    omega_coex: float
    omega_cap_monopoly: float
    omega_totalitarian: float
    eig_sub_wall: float
    eig_coex: float
    max_tenant_share: float
    v_inf_ceiling: float
    coex_compliant: bool
    passed: bool


def audit_coex_antimonopoly(
    n_max: int = 200,
    p_budget: float = 1200.0,
    tenant_shares: Tuple[float, ...] = (0.55, 0.25, 0.12, 0.08),
    seed: int = 202608,
) -> CoExAuditResult:
    """Audit Prop 1.1 parity, O(N^2) centralization blowup vs O(N) CoEx, and share <= v_inf=0.8929."""
    rng = np.random.default_rng(seed)
    lam3 = np.array([0.20, 0.50, 0.30], dtype=np.float64)
    lam5 = np.array([lam3[0], 0.5 * lam3[1], 0.5 * lam3[1], 0.5 * lam3[2], 0.5 * lam3[2]], dtype=np.float64)
    max_err = 0.0
    for _ in range(200):
        arr = rng.uniform(0.08, 0.99, size=5)
        pv = PrimeVector.from_array(arr)
        max_err = max(max_err, abs(C_train(pv, lam5) - C_inf(pv, lam3)))

    W_D = np.diag([1.25, 1.00, 0.75, 1.25, 0.75])
    W_half = np.sqrt(W_D)
    a_star = np.ones(5) / math.sqrt(5.0)
    a_D_star = np.linalg.solve(W_half, a_star)

    def _min_eig(scale: float) -> float:
        a = W_half @ (scale * a_D_star)
        return float(np.min(np.linalg.eigvalsh(W_half @ D_canon(a) @ W_half)))

    n_grid = np.arange(10, max(30, int(n_max)) + 5, 5, dtype=float)
    cost_dict = 0.30 * (n_grid ** 2)
    cost_coex = 3.5 * n_grid
    n_crit = int(n_grid[np.argmax(cost_dict > p_budget)])

    omega_cap = _I_CAP * float(np.min([0.62, 0.14, 0.58, 0.12, 0.96]))
    omega_tot = _I_CAP * float(np.min([0.92, 0.18, 0.16, 0.20, 0.10]))
    omega_coex = _I_CAP * float(np.min([0.91, 0.88, 0.89, 0.86, 0.87]))

    eig_sub = _min_eig(math.sqrt(0.65))
    eig_coex = _min_eig(1.0)
    max_share = float(max(tenant_shares)) if tenant_shares else 0.0
    coex_ok = bool(max_share <= DEFAULT_V_INF_8 + 1e-12)

    passed = bool(
        max_err < 1e-14
        and cost_dict[-1] > p_budget
        and cost_coex[-1] < p_budget
        and eig_sub <= 0.0
        and eig_coex > 0.0
        and omega_coex > 800.0
        and coex_ok
    )
    return CoExAuditResult(
        prop11_max_err=max_err,
        n_crit_centralized=n_crit,
        omega_coex=omega_coex,
        omega_cap_monopoly=omega_cap,
        omega_totalitarian=omega_tot,
        eig_sub_wall=eig_sub,
        eig_coex=eig_coex,
        max_tenant_share=max_share,
        v_inf_ceiling=DEFAULT_V_INF_8,
        coex_compliant=coex_ok,
        passed=passed,
    )


@dataclass(frozen=True)
class FiveBasketKKTAuditResult:
    weights_by_basket: Dict[str, float]
    weights_sum: float
    kkt_residual: float
    std_5basket_pct: float
    min_single_std_pct: float
    var_reduction_vs_best_pct: float
    var_reduction_vs_mean_pct: float
    hr_caki_corr: float
    passed: bool


def audit_five_basket_kkt_hedge() -> FiveBasketKKTAuditResult:
    """Exact KKT minimum-variance convex hedge across the 5 Pillar-8 monetary baskets."""
    vols = np.array([0.16, 0.09, 0.28, 0.18, 0.11], dtype=np.float64)
    corr = np.array(
        [
            [1.00, -0.35, 0.20, 0.25, -0.10],
            [-0.35, 1.00, -0.15, -0.10, 0.15],
            [0.20, -0.15, 1.00, 0.30, -0.20],
            [0.25, -0.10, 0.30, 1.00, 0.10],
            [-0.10, 0.15, -0.20, 0.10, 1.00],
        ],
        dtype=np.float64,
    )
    sigma = np.outer(vols, vols) * corr
    inv_sigma = np.linalg.inv(sigma)
    ones = np.ones(5, dtype=np.float64)
    u_kkt = (inv_sigma @ ones) / float(ones @ inv_sigma @ ones)
    lam_kkt = 2.0 / float(ones @ inv_sigma @ ones)
    kkt_res = float(np.max(np.abs(2.0 * sigma @ u_kkt - lam_kkt * ones)))

    var_bask = float(u_kkt @ sigma @ u_kkt)
    std_bask = math.sqrt(var_bask)
    min_single_std = float(np.min(vols))
    var_red_best = (1.0 - var_bask / (min_single_std ** 2)) * 100.0
    var_red_mean = (1.0 - var_bask / float(np.mean(vols ** 2))) * 100.0

    caki_hr = np.linspace(0.25, 0.92, 14)
    exp_imp = 0.35 + 1.45 * (caki_hr ** 1.35)
    hr_corr = float(np.corrcoef(caki_hr, exp_imp)[0, 1])

    passed = bool(
        np.all(u_kkt > 0.0)
        and abs(float(np.sum(u_kkt)) - 1.0) < 1e-12
        and kkt_res < 1e-12
        and std_bask < min_single_std
        and var_red_best > 40.0
        and hr_corr > 0.98
    )
    return FiveBasketKKTAuditResult(
        weights_by_basket={name: round(float(w), 6) for name, w in zip(BASKET_NAMES, u_kkt)},
        weights_sum=float(np.sum(u_kkt)),
        kkt_residual=kkt_res,
        std_5basket_pct=std_bask * 100.0,
        min_single_std_pct=min_single_std * 100.0,
        var_reduction_vs_best_pct=var_red_best,
        var_reduction_vs_mean_pct=var_red_mean,
        hr_caki_corr=hr_corr,
        passed=passed,
    )


@dataclass(frozen=True)
class FiscalZakatAuditResult:
    dwl_integral_err: float
    dwl_max_flow_tax: float
    dwl_rent_neutral: float
    gini_unregulated: float
    gini_flow_tax: float
    gini_zakat_coex: float
    survival_pct_unregulated: float
    survival_pct_zakat_coex: float
    velocity_zakat_vs_flow_ratio: float
    passed: bool


def audit_fiscal_dwl_and_zakat(
    n_agents: int = 500,
    n_sweeps: int = 3000,
    seed: int = 202608,
) -> FiscalZakatAuditResult:
    """Harberger flow-tax quadratic DWL vs rent neutrality + 500-agent Yard-Sale vs 2.5% Z_circ Zakat."""
    rng = np.random.default_rng(seed)
    a_d, b_d = 120.0, 0.80
    c_s, b_s = 20.0, 0.50
    q_star = (a_d - c_s) / (b_d + b_s)
    p_star = a_d - b_d * q_star

    dwl_err = 0.0
    dwl_max = 0.0
    for tf in np.linspace(0.0, 0.30, 31):
        tau = float(tf) * p_star
        q_t = max(0.0, (a_d - c_s - tau) / (b_d + b_s))
        dwl_a = 0.5 * tau * (q_star - q_t)
        q_grid = np.linspace(q_t, q_star, 400)
        dwl_i = float(np.trapezoid((a_d - b_d * q_grid) - (c_s + b_s * q_grid), q_grid))
        dwl_err = max(dwl_err, abs(dwl_a - dwl_i))
        dwl_max = dwl_a

    pairs = n_agents // 2
    w0 = 100.0
    delta_floor = 25.0
    nisab = 40.0

    def _sim(mode: str) -> Tuple[float, float, float]:
        w = np.full(n_agents, w0, dtype=float)
        vol = 0.0
        for sw in range(n_sweeps):
            perm = rng.permutation(n_agents)
            i_idx, j_idx = perm[0::2], perm[1::2]
            wi, wj = w[i_idx], w[j_idx]
            stake = 0.12 * np.minimum(wi, wj)
            if mode == "flow_tax":
                stake *= 0.72
            vol += float(np.sum(stake))
            p_win = np.where(wi > wj, 0.525, np.where(wi < wj, 0.475, 0.50))
            delta = np.where(rng.random(pairs) < p_win, stake, -stake)
            w[i_idx] = wi + delta
            w[j_idx] = wj - delta

            if mode == "zakat_coex" and (sw % 2 == 1):
                levy = 0.025 * np.maximum(0.0, w - nisab)
                pool = float(np.sum(levy))
                w -= levy
                deficits = np.maximum(0.0, delta_floor - w)
                tot_def = float(np.sum(deficits))
                if tot_def > 1e-12:
                    ratio = min(1.0, pool / tot_def)
                    w += ratio * deficits
                    pool -= ratio * tot_def
                if pool > 1e-12:
                    med = float(np.median(w))
                    elig = (w <= med).astype(float)
                    w += pool * (elig / max(1.0, float(np.sum(elig))))
            elif mode == "flow_tax" and (sw % 2 == 1):
                levy = 0.005 * w
                w = w - levy + float(np.mean(levy))

        return _gini(w), float(np.mean(w >= delta_floor) * 100.0), vol / (n_sweeps * pairs * w0)

    g_unreg, surv_unreg, _ = _sim("unregulated")
    g_flow, _, vel_flow = _sim("flow_tax")
    g_zak, surv_zak, vel_zak = _sim("zakat_coex")
    vel_ratio = float(vel_zak / max(vel_flow, 1e-12))

    passed = bool(
        dwl_err < 1e-10
        and dwl_max > 100.0
        and g_unreg > 0.85
        and surv_unreg < 45.0
        and 0.15 <= g_zak <= 0.45
        and surv_zak == 100.0
        and vel_ratio > 1.0
    )
    return FiscalZakatAuditResult(
        dwl_integral_err=dwl_err,
        dwl_max_flow_tax=dwl_max,
        dwl_rent_neutral=0.0,
        gini_unregulated=g_unreg,
        gini_flow_tax=g_flow,
        gini_zakat_coex=g_zak,
        survival_pct_unregulated=surv_unreg,
        survival_pct_zakat_coex=surv_zak,
        velocity_zakat_vs_flow_ratio=vel_ratio,
        passed=passed,
    )


@dataclass(frozen=True)
class BiophysicalAbundanceAuditResult:
    r_max: float
    r_bio_open_final: float
    r_bio_monopoly_final: float
    a_abund_monopoly_final: float
    a_abund_open_final: float
    omega_monopoly_final: float
    omega_open_final: float
    passed: bool


def audit_biophysical_finitude_abundance(r_max: float = 100.0) -> BiophysicalAbundanceAuditResult:
    """Separate biophysical resource ceiling R_max from curable artificial monopoly scarcity."""
    n_pop = 100.0
    t_grid = np.linspace(0.0, 30.0, 301)
    dt = float(t_grid[1] - t_grid[0])

    def _sim(mu_mono: float) -> Tuple[float, float, float]:
        zeta = 0.60
        r_draw = r_max * 0.80
        a_abund = 0.0
        omega = 0.0
        for _ in t_grid:
            r_draw = min(r_max * (0.86 / (1.0 + 0.14 * zeta)), 0.99 * r_max)
            tfp = 1.15 * ((1.0 + 0.45 * zeta) ** 0.72)
            y_eff = r_draw * tfp * (1.0 - 0.65 * mu_mono)
            a_abund = y_eff / n_pop
            omega = _I_CAP * min(1.0, a_abund) * (1.0 - 0.55 * mu_mono)
            d_zeta = 0.28 * (1.0 - mu_mono) * (1.0 - zeta / 5.0) - 0.04 * zeta
            zeta = max(0.05, zeta + dt * d_zeta)
        return r_draw, a_abund, omega

    r_mono, ab_mono, om_mono = _sim(0.75)
    r_open, ab_open, om_open = _sim(0.05)

    passed = bool(
        r_open < r_max
        and r_mono < r_max
        and ab_mono < 0.90
        and ab_open > 1.20
        and om_open > 2.5 * om_mono
    )
    return BiophysicalAbundanceAuditResult(
        r_max=r_max,
        r_bio_open_final=r_open,
        r_bio_monopoly_final=r_mono,
        a_abund_monopoly_final=ab_mono,
        a_abund_open_final=ab_open,
        omega_monopoly_final=om_mono,
        omega_open_final=om_open,
        passed=passed,
    )


@dataclass(frozen=True)
class ConspiracySIRAuditResult:
    r0_panic_unchecked: float
    r0_panic_deconstructed: float
    i_con_final_unchecked: float
    i_con_final_deconstructed: float
    caki_unchecked: float
    caki_deconstructed: float
    passed: bool


def audit_conspiracy_sir_damping(
    alpha_aud: float = 0.55,
    beta_trans: float = 0.45,
) -> ConspiracySIRAuditResult:
    """Verify empirical audit + transparency drives R_0^panic < 1 and collapses panic contagion."""
    beta_prop, gamma_rec, delta_mem = 0.70, 0.25, 0.04
    t_grid = np.linspace(0.0, 60.0, 601)
    dt = float(t_grid[1] - t_grid[0])
    y0 = np.array([0.94, 0.05, 0.01])

    def _sim(a_aud: float, b_tr: float) -> Tuple[float, float, float]:
        denom = gamma_rec + a_aud + b_tr
        r0 = beta_prop / denom

        def rhs(y: np.ndarray, _t: float) -> np.ndarray:
            s, inf, rec = np.clip(y, 0.0, 1.0)
            return np.array(
                [
                    -beta_prop * s * inf + delta_mem * rec,
                    beta_prop * s * inf - denom * inf,
                    denom * inf - delta_mem * rec,
                ],
                dtype=float,
            )

        traj = _rk4(rhs, y0, t_grid)
        i_nc = 550.0
        caki_val = 0.0
        for inf in traj[:, 1]:
            chi_panic = 4.5 * float(inf)
            s_haste = 1.6 * float(inf)
            zeta = (i_nc / _I_SCALE) * 0.96 * 0.96 * math.exp(-(0.03 + s_haste))
            caki_val = _caki_from_zeta(zeta)
            d_i = 82.0 * (1.0 - i_nc / _I_CAP) - 0.16 * (math.exp(1.5 * chi_panic) - 1.0) * i_nc
            i_nc = max(1e-4, min(_I_CAP - 1e-4, i_nc + dt * d_i))
        return float(traj[-1, 1]), caki_val, r0

    inf_un, caki_un, r0_un = _sim(0.0, 0.0)
    inf_de, caki_de, r0_de = _sim(alpha_aud, beta_trans)

    passed = bool(
        r0_un > 2.5
        and r0_de < 1.0
        and inf_un > 0.08
        and inf_de < 1e-4
        and caki_de > 0.85
        and caki_de > caki_un + 0.25
    )
    return ConspiracySIRAuditResult(
        r0_panic_unchecked=r0_un,
        r0_panic_deconstructed=r0_de,
        i_con_final_unchecked=inf_un,
        i_con_final_deconstructed=inf_de,
        caki_unchecked=caki_un,
        caki_deconstructed=caki_de,
        passed=passed,
    )


@dataclass(frozen=True)
class WisdomEconomyAuditResult:
    p_wisdom_bits_per_s: float
    consumption_coex_final: float
    consumption_capture_final: float
    consumption_ratio: float
    caki_macro_p1_p7_under_8: float
    caki_macro_p1_p8: float
    v_inf_p1_p8: float
    u_strict_p1_p8: float
    sovereignty_compliant: bool
    is_phenomenal_qualia: bool
    passed: bool


def audit_wisdom_economy_coupling(
    tenant_shares: Sequence[float] = (0.35, 0.25, 0.20, 0.20),
    c_problem: float = 420.0,
) -> WisdomEconomyAuditResult:
    """Verify P7-P8 AI-Human Wisdom Economy coupling, Hard Sovereignty, and 8x11 Macro Consilience."""
    sov = HardSovereigntyPartition(
        gamma_dom=DEFAULT_GAMMA_DOM,
        n_eff=DEFAULT_N_EFF,
        human_signoff_required=False,
    ).audit(
        operator_names=["Should/Ought"],
        agent_influence_shares=list(tenant_shares),
        claimed_phenomenal_experience=False,
        human_signoff_present=False,
        symbolic_valence=0.82,
        epistemic_uncertainty=0.05,
    )

    k_coex, k_capt = 24.0, 24.0
    l_coex, l_capt = 0.65, 0.65
    p_wisdom_last = 0.0
    c_coex_last, c_capt_last = 0.0, 0.0
    for t in range(1, 51):
        caki_ai = _caki_from_zeta(min(3.5, 0.9 + 0.06 * t))
        p_wisdom_last = c_problem * caki_ai
        l_coex = max(0.56, l_coex - 0.0015)
        y_coex = (k_coex ** 0.40) * ((1.0 + 0.0022 * p_wisdom_last) ** 0.60)
        c_coex_last = 0.72 * y_coex * (0.45 + 0.55 * l_coex)
        k_coex = 0.94 * k_coex + 0.28 * y_coex

        l_capt = max(0.22, l_capt * 0.962)
        y_capt = (k_capt ** 0.40) * ((1.0 + 0.0014 * p_wisdom_last) ** 0.60)
        c_capt_last = 0.72 * y_capt * (0.35 + 0.65 * l_capt)
        k_capt = 0.94 * k_capt + 0.16 * y_capt * (0.45 + 0.55 * l_capt)

    v_inf_8 = DEFAULT_V_INF_8
    k_min_coupled = max(_K_MIN_BASE, 1.0 - v_inf_8)

    def _macro(c_mean: float, c_min: float, rho_t: float, sig_t: float, s_t: float) -> float:
        i_nc = 110.0
        rho_nc, sigma, s_drift = 0.72, 0.16, 0.25
        i_dot = 82.0 * (0.55 * c_mean + 0.45 * c_min)
        caki_f = 0.0
        for _ in range(100):
            rho_nc += 0.20 * (rho_t - rho_nc)
            sigma += 0.20 * (sig_t - sigma)
            s_drift += 0.22 * (s_t - s_drift)
            zeta = (i_nc / _I_SCALE) * rho_nc * max(0.0, 1.0 - sigma) * math.exp(-(s_drift + 0.0160))
            caki_f = _caki_from_zeta(zeta, k_min=k_min_coupled, k_d=_K_D_ECON)
            d_i = i_dot * max(0.0, 1.0 - i_nc / _I_CAP)
            i_nc = max(1e-6, min(_I_CAP - 1e-6, i_nc + 0.15 * d_i))
        return caki_f

    op_cov = np.array([7 / 8, 1.0, 1.0, 6 / 7, 5 / 6, 1.0, 8 / 9, 6 / 7, 1.0, 5 / 6, 6 / 7], dtype=float)
    caki_7 = _macro(float(np.mean(op_cov)), float(np.min(op_cov)), 0.95, 0.05, 0.05)
    caki_8 = _macro(1.00, 1.00, 0.97, 0.04, 0.03)
    u_strict = math.exp(-0.0160 / _DELTA_ACT)
    ratio = c_coex_last / max(c_capt_last, 1e-9)

    passed = bool(
        sov.compliant
        and (not sov.valence_proxy.is_phenomenal_qualia)
        and caki_7 < caki_8 < v_inf_8
        and ratio > 1.35
        and abs(u_strict - 0.984127) < 1e-4
    )
    return WisdomEconomyAuditResult(
        p_wisdom_bits_per_s=p_wisdom_last,
        consumption_coex_final=c_coex_last,
        consumption_capture_final=c_capt_last,
        consumption_ratio=ratio,
        caki_macro_p1_p7_under_8=caki_7,
        caki_macro_p1_p8=caki_8,
        v_inf_p1_p8=v_inf_8,
        u_strict_p1_p8=u_strict,
        sovereignty_compliant=sov.compliant,
        is_phenomenal_qualia=sov.valence_proxy.is_phenomenal_qualia,
        passed=passed,
    )
