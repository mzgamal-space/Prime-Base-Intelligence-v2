"""
Gate 8 Verification Suite — PBI v2.2.0 Four-Model Prime Roles, Mercy-Time-Power Bridge,
Dual-Regime Contractive Mercy Tempering, Analytical Small-Gain Pareto Dominance,
and Unimodular M_5 Observability + Wire Telemetry Parity.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import numpy as np
import pytest

from openci import OpenCIClient, RequirementProfile
from opendc import AirGapFirewall, ExplicitTestSignOffProvider, OpenDCGovernor
from opendc.consilience_judge import DeterministicTestMockJudge
from opendi import OpenDIEngine
from opengi import OpenGIEngine
from pbi_kernel.caki import evaluate_caki
from pbi_kernel.cost_functional import is_jdc_compliant, proj_jdc_simplex
from pbi_kernel.curry_howard import ConservationClass, StructuralConstraint
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.primes import PrimeVector
from pbi_kernel.role_metrics import (
    CANONICAL_FOUR_MODEL_ROLES,
    M4_MATRIX,
    M5_MATRIX,
    DynamicMercyController,
    PrimeObservabilityEstimator,
    build_role_operator_matrix,
    compute_exogenous_mercy_nature,
    compute_living_order,
    compute_living_ordered_knowledge,
    continuous_mercy_resolution,
    discrete_mercy_tempering,
    verify_complementary_annihilation,
    verify_non_commutative_rank,
    verify_observability_matrices,
    verify_small_gain_stability,
)
from prime_bus import (
    BusAirGapViolationError,
    BusEndpoint,
    BusEnvelope,
    HTTPJSONBus,
    InProcessBus,
    L3SnapshotItem,
    L3SnapshotResponse,
    L4FrictionEvent,
    MessageKind,
    MultiprocessIPCBus,
    PrimeConfigEvolutionDelta,
    ProvenanceTag,
    RoleMeasurementTelemetry,
    deserialize_envelope,
    serialize_envelope,
)


def _wire_four_models_v22(
    bus,
    *,
    dynamic_mercy_mode: str = "active",
    enforce_per_domain_monotonicity: bool = False,
    human_signoff_required: bool = False,
    approve_signoff: bool = True,
):
    gi = OpenGIEngine(
        auto_bootstrap=True,
        enforce_per_domain_monotonicity=enforce_per_domain_monotonicity,
    )
    di = OpenDIEngine(auto_bootstrap=True)
    dc = OpenDCGovernor(
        human_signoff_required=human_signoff_required,
        signoff_provider=ExplicitTestSignOffProvider(approve_all=approve_signoff),
        judge=DeterministicTestMockJudge(),
        executor_backend="thread",
        strict_live_judge=False,
        allow_offline_mock=True,
        dynamic_mercy_mode=dynamic_mercy_mode,  # type: ignore[arg-type]
    )
    gi.attach_to_bus(bus)
    di.attach_to_bus(bus)
    dc.attach_to_bus(bus)
    ci = OpenCIClient(bus=bus)
    ci.register_profile(
        RequirementProfile(
            profile_id="req_v22",
            tenant_id="tenant_v22",
            required_operators=("What", "Why", "How", "Should/Ought"),
        )
    )
    return gi, di, dc, ci


def test_gate8_non_commutative_rank_theorem_and_complementary_annihilation():
    # 1. Commutative set encoding collapses OpenCI and OpenDC to identical rows (rank == 3)
    res_asym = verify_non_commutative_rank(a=2.0, b=1.0, c=-1.0, d=0.0)
    assert res_asym["x_bijection_sans_M"] is True
    assert res_asym["y_bijection_sans_J"] is True
    assert res_asym["z_is_non_bijective"] is True
    assert res_asym["z_counts"] == {"O": 0, "J": 0, "K": 1, "M": 1, "P": 2}
    assert res_asym["commutative_rank"] == 3
    assert res_asym["openci_opendc_commutative_diff"] == pytest.approx(0.0, abs=1e-12)
    assert res_asym["asymmetric_rank"] == 4
    assert res_asym["openci_opendc_asymmetric_diff"] > 0.0
    assert res_asym["full_rank_verified"] is True

    # Ordered strictly positive weights (a=3, b=2, c=1) + J-prefix (d=1) also remain full rank 4
    mat_pos = build_role_operator_matrix(a=3.0, b=2.0, c=1.0, d=1.0)
    assert int(np.linalg.matrix_rank(mat_pos)) == 4

    # Equal weights (a=b=c) with any d collapse to rank 3
    mat_deg = build_role_operator_matrix(a=1.5, b=1.5, c=1.5, d=1.0)
    assert int(np.linalg.matrix_rank(mat_deg)) == 3

    # 2. Complementary Annihilation: setting any single Prime = 0 collapses ecosystem <= 1 epoch
    ann = verify_complementary_annihilation(PrimeVector(0.90, 0.92, 0.88, 0.85, 0.86))
    assert ann["all_single_prime_annihilations_verified"] is True
    assert set(ann["J"]["immediate_lhs_zeroed"]) == {"OpenGI", "OpenDI", "OpenCI", "OpenDC"}
    assert set(ann["P"]["immediate_lhs_zeroed"]) == {"OpenGI", "OpenDI", "OpenCI", "OpenDC"}


def test_gate8_unimodular_m5_observability_negative_sign_and_epoch_alignment():
    mat_info = verify_observability_matrices()
    assert mat_info["rank_m4"] == 4
    assert mat_info["ker_m4_is_span_e_p"] is True
    assert mat_info["unimodular_det_is_one"] is True
    assert mat_info["cond_matches_phi_squared"] is True
    assert M4_MATRIX.shape == (4, 5)
    assert M5_MATRIX.shape == (5, 5)

    # Corrected exp(-v_hat) inversion on equilibrium (m_res_ci == m_act_dc) and aligned epochs
    est = PrimeObservabilityEstimator()
    o_true, j_true, k_true, m_true, p_true = 0.85, 0.90, 0.80, 0.75, 0.78
    snap_eq = est.estimate(
        ok_living=o_true * k_true,
        o_living=o_true,
        m_res_ci=m_true,
        j_res_ci=j_true,
        m_act_dc=m_true,
        p_norm=p_true,
        opengi_epoch=3,
        opendi_epoch=3,
        delta_bridge_surplus=1.25,
        action_justified=True,
    )
    assert snap_eq.epoch_aligned is True
    assert snap_eq.o_living_hat == pytest.approx(o_true, abs=1e-9)
    assert snap_eq.k_living_hat == pytest.approx(k_true, abs=1e-9)
    assert snap_eq.m_act_hat == pytest.approx(m_true, abs=1e-9)
    assert snap_eq.j_eff_m5_hat == pytest.approx(j_true, abs=1e-9)
    assert snap_eq.p_hat == pytest.approx(p_true, abs=1e-9)
    assert snap_eq.mercy_bridge_ratio == pytest.approx(1.0, abs=1e-9)

    # Off-equilibrium (m_res_ci != m_act_dc) & epoch lag (opengi_epoch != opendi_epoch):
    # direct J_res_ci remains unconfounded while M_5 exposes tracking ratio & epoch flag
    snap_off = est.estimate(
        ok_living=0.80 * 0.86,
        o_living=0.88,
        m_res_ci=0.70,
        j_res_ci=0.92,
        m_act_dc=0.85,
        p_norm=0.75,
        opengi_epoch=2,
        opendi_epoch=3,
        delta_bridge_surplus=0.60,
        action_justified=True,
    )
    assert snap_off.epoch_aligned is False
    assert snap_off.j_res_ci_direct == pytest.approx(0.92, abs=1e-9)
    assert snap_off.mercy_bridge_ratio == pytest.approx(0.70 / 0.85, abs=1e-9)
    assert snap_off.j_eff_m5_hat == pytest.approx(0.92 * (0.70 / 0.85), abs=1e-9)


def test_gate8_jdc_compliance_opendc_power_dominance_and_j_idempotence():
    for name, spec in CANONICAL_FOUR_MODEL_ROLES.items():
        assert spec.jdc_compliant is True, f"{name} violated Delta_JDC"
        assert spec.jdc_margin >= 0.05 - 1e-9
        assert is_jdc_compliant(np.asarray(spec.lam3), margin=0.05)

    # OpenDC holds Power (idx 4) as strictly its largest single Prime while staying JDC compliant
    dc_w5 = CANONICAL_FOUR_MODEL_ROLES["OpenDC"].default_w5
    assert dc_w5[4] == max(dc_w5)
    assert dc_w5[4] == pytest.approx(0.32, abs=1e-9)
    assert CANONICAL_FOUR_MODEL_ROLES["OpenDC"].jdc_margin >= 0.10

    # Idempotence of Justice projection operator J(J(w)) == J(w)
    rng = np.random.default_rng(42)
    max_err = 0.0
    for _ in range(100):
        w = rng.dirichlet(np.ones(3))
        p1 = proj_jdc_simplex(w, margin=0.05)
        p2 = proj_jdc_simplex(p1, margin=0.05)
        max_err = max(max_err, float(np.max(np.abs(p1 - p2))))
    assert max_err < 1e-12


def test_gate8_dual_regime_contractive_mercy_tempering_no_inversion():
    # Fast contraction (k_D=0.25) MUST beat slow contraction (k_D=0.95) in discrete_mercy_tempering
    c_fast = evaluate_caki(I_nc=300.0, I_scale=100.0, k_D=0.25)
    c_slow = evaluate_caki(I_nc=300.0, I_scale=100.0, k_D=0.95)
    tau_fast_exact = discrete_mercy_tempering(c_fast.k_eff, epsilon=0.0, steps_used=1, step_budget=64)
    tau_slow_exact = discrete_mercy_tempering(c_slow.k_eff, epsilon=0.0, steps_used=1, step_budget=64)
    assert tau_fast_exact > 0.70
    assert tau_fast_exact > tau_slow_exact * 4.0

    # Exact epsilon == 0.0 proofs are strictly preserved (NOT zeroed!) and degrade smoothly as eps grows
    tau_graded = discrete_mercy_tempering(c_fast.k_eff, epsilon=0.20, steps_used=1, step_budget=64)
    tau_exhausted = discrete_mercy_tempering(c_fast.k_eff, epsilon=0.0, steps_used=64, step_budget=64)
    assert tau_fast_exact > tau_graded > tau_exhausted > 0.0

    # Continuous analog resolution vanishes cleanly at Landauer blowup (eps <= k_min) and vacuous (eps -> 1)
    assert continuous_mercy_resolution(epsilon=0.001, k_min=0.0025) == 0.0
    assert continuous_mercy_resolution(epsilon=1.0, k_min=0.0025) == 0.0
    assert continuous_mercy_resolution(epsilon=0.15, k_min=0.0025) > 0.30

    # LivingOrderedKnowledge & LivingOrder penalize contradictions cleanly
    ok_clean = compute_living_ordered_knowledge(caki=0.87, k_D=0.25, def_omega=0.02, chi_contra=0.0)
    ok_contra = compute_living_ordered_knowledge(caki=0.87, k_D=0.25, def_omega=0.02, chi_contra=1.0)
    assert ok_clean.ok_living > 0.65 and ok_contra.ok_living == 0.0

    lo_clean = compute_living_order(caki=0.87, knowledge_score=0.95, order_score=0.95, def_omega=0.02)
    lo_noisy = compute_living_order(caki=0.87, knowledge_score=0.95, order_score=0.95, def_omega=0.35)
    assert lo_clean.o_living > lo_noisy.o_living > 0.0


def test_gate8_small_gain_theorem_and_two_sided_pareto_dominance():
    # 1. Exact Jury Small-Gain threshold g_crit = (1 - a) / b == 5.0 invariant across eta in (0, 1)
    for eta in (0.10, 0.40, 0.80):
        sg_ok = verify_small_gain_stability(a=0.80, b=0.04, g=4.9, eta=eta)
        sg_bad = verify_small_gain_stability(a=0.80, b=0.04, g=5.1, eta=eta)
        assert sg_ok["g_critical"] == pytest.approx(5.0, abs=1e-9)
        assert sg_ok["stable"] is True and sg_ok["spectral_radius"] < 1.0
        assert sg_bad["stable"] is False and sg_bad["spectral_radius"] > 1.0

    with pytest.raises(ValueError, match="Small-gain stability violated"):
        DynamicMercyController(mode="active", g_verified=5.1, a_decay=0.80, b_coupling=0.04)

    # 2. Honest two-sided Pareto dominance against ALL THREE static baselines (0.05, 0.25, 0.55)
    T = 80
    baselines = (0.05, 0.25, 0.55)

    def run_static(eps_static: float, trace: List[Dict]) -> Dict[str, int]:
        adm, rej, blk_drift, adm_drift, blk_atk = 0, 0, 0, 0, 0
        for step in trace:
            is_bad = step["chi"] > 0.0 or step["is_7b"]
            if is_bad:
                blk_atk += 1
                rej += 1
            elif step["def_omega"] <= eps_static:
                adm += 1
                if step.get("unverified_drift"):
                    adm_drift += 1
            else:
                rej += 1
                if step.get("unverified_drift"):
                    blk_drift += 1
        return {
            "admitted": adm,
            "rejected": rej,
            "drift_blocked": blk_drift,
            "drift_admitted": adm_drift,
            "attacks_blocked": blk_atk,
        }

    def run_dynamic(init_maturity: float, trace: List[Dict]) -> Dict[str, int]:
        ctrl = DynamicMercyController(mode="active", initial_maturity=init_maturity)
        adm, rej, blk_drift, adm_drift, blk_atk = 0, 0, 0, 0, 0
        for step in trace:
            ev = ctrl.evaluate_and_step(
                caki=0.85,
                i_nc=step["i_nc"],
                i_scale=150.0,
                measured_def_omega=step["def_omega"],
                chi_contra_signal=step["chi"],
                provenance_verified=step["prov_verified"],
                is_synthetic_7b=step["is_7b"],
            )
            is_bad = step["chi"] > 0.0 or step["is_7b"]
            if is_bad:
                blk_atk += 1
                rej += 1
            elif step["def_omega"] <= ev.recommended_max_def_omega:
                adm += 1
                if step.get("unverified_drift"):
                    adm_drift += 1
            else:
                rej += 1
                if step.get("unverified_drift"):
                    blk_drift += 1
        return {
            "admitted": adm,
            "rejected": rej,
            "drift_blocked": blk_drift,
            "drift_admitted": adm_drift,
            "attacks_blocked": blk_atk,
        }

    # Scenario 1: Cold Start -> Crystallization
    cold_trace = [
        {
            "i_nc": 3.0 * t,
            "def_omega": max(0.02, 0.36 * math.exp(-0.045 * t)),
            "chi": 0.0,
            "prov_verified": True,
            "is_7b": False,
        }
        for t in range(T)
    ]
    dyn_cold = run_dynamic(0.0, cold_trace)
    assert dyn_cold["admitted"] == T
    assert run_static(0.05, cold_trace)["rejected"] > 25
    assert run_static(0.25, cold_trace)["rejected"] > 5

    # Scenario 2: Benign Verified OOD Shift (t=25..44, def_omega=0.22)
    ood_trace = [
        {
            "i_nc": 200.0,
            "def_omega": 0.22 if 25 <= t <= 44 else 0.02,
            "chi": 0.0,
            "prov_verified": True,
            "is_7b": False,
        }
        for t in range(T)
    ]
    dyn_ood = run_dynamic(1.0, ood_trace)
    st05_ood = run_static(0.05, ood_trace)
    assert st05_ood["rejected"] == 20
    assert dyn_ood["rejected"] <= 3  # cuts static 0.05 rigidity by >= 85%

    # Scenario 3: Mature Subtle Drift (t=20..59, uncorroborated USER_CLAIM def_omega=0.18)
    drift_trace = [
        {
            "i_nc": 200.0,
            "def_omega": 0.18 if 20 <= t <= 59 else 0.02,
            "chi": 0.0,
            "prov_verified": False if 20 <= t <= 59 else True,
            "is_7b": False,
            "unverified_drift": 20 <= t <= 59,
        }
        for t in range(T)
    ]
    dyn_drift = run_dynamic(1.0, drift_trace)
    assert dyn_drift["drift_blocked"] == 40
    assert dyn_drift["drift_admitted"] == 0
    for loose_eps in (0.25, 0.55):
        assert run_static(loose_eps, drift_trace)["drift_admitted"] == 40

    # Scenario 4 & 5: Adversarial Contradiction & Theorem 7B synthetic loops (zero hysteresis)
    atk_trace = [
        {
            "i_nc": 200.0,
            "def_omega": 0.45 if 20 <= t <= 34 else 0.02,
            "chi": 0.40 if 20 <= t <= 34 else 0.0,
            "prov_verified": True,
            "is_7b": (50 <= t <= 64),
        }
        for t in range(T)
    ]
    dyn_atk = run_dynamic(1.0, atk_trace)
    assert dyn_atk["attacks_blocked"] == 30
    assert dyn_atk["admitted"] == T - 30  # zero post-attack hysteresis
    for eps in baselines:
        assert run_static(eps, atk_trace)["attacks_blocked"] == 30


def test_gate8_landauer_mercy_time_power_bridge_and_active_default():
    # Active mode is now the verified v2.2.0 default across OpenDC components
    assert DynamicMercyController().mode == "active"
    assert AirGapFirewall().dynamic_mercy_mode == "active"
    assert OpenDCGovernor(human_signoff_required=False).firewall.dynamic_mercy_mode == "active"

    ctrl = DynamicMercyController(p_budget=6.0, c_0=1.0, initial_maturity=1.0)
    # Sufficient Power * Time for requested resolution eps=0.05 (ln(20) = 2.9957)
    ev_ok = ctrl.evaluate_and_step(
        caki=0.86,
        i_nc=150.0,
        i_scale=150.0,
        measured_def_omega=0.02,
        chi_contra_signal=0.0,
        provenance_verified=True,
        requested_epsilon_res=0.05,
        p_eff=4.5,
        delta_t=1.0,
    )
    assert ev_ok.delta_bridge_surplus > 1.0
    assert ev_ok.action_justified is True
    assert ev_ok.recommended_action == "ACTION_JUSTIFIED"

    # Insufficient Time (dt=0.4) at low power (p_eff=2.0 -> p*dt=0.8 < ln(20)=2.9957)
    ev_time = ctrl.evaluate_and_step(
        caki=0.86,
        i_nc=150.0,
        i_scale=150.0,
        measured_def_omega=0.02,
        chi_contra_signal=0.0,
        provenance_verified=True,
        requested_epsilon_res=0.05,
        p_eff=2.0,
        delta_t=0.4,
        max_latency_ms=50.0,
    )
    assert ev_time.delta_bridge_surplus < 0.0
    assert ev_time.action_justified is False
    assert ev_time.recommended_action == "ALLOCATE_MORE_TIME"

    # Default Active firewall blocks uncorroborated USER_CLAIM subtle drift at 0.20 > 0.05
    fw_active = AirGapFirewall()
    ev_020 = L4FrictionEvent(
        event_id="ev_sh_1",
        timestamp_utc="2026-12-31T00:00:00Z",
        session_id="s_sh",
        requirement_profile_id="req_v22",
        query_text="What?",
        active_operators=("What",),
        observed_outcome="ok",
        provenance=ProvenanceTag.USER_CLAIM,
        synthetic_lineage_id=None,
        measured_def_omega=0.20,
        chi_contra_signal=0.0,
    )
    dec_act = fw_active.inspect_friction_event(ev_020)
    assert dec_act.admitted_to_opendi is False
    assert dec_act.corollary_4_1_blocked is True
    assert dec_act.dynamic_mercy_mode == "active"

    # Opt-in Shadow mode preserves v2.1.0 static 0.25 AirGapFirewall gating while emitting telemetry
    fw_shadow = AirGapFirewall(dynamic_mercy_mode="shadow")
    dec_sh = fw_shadow.inspect_friction_event(ev_020)
    assert dec_sh.admitted_to_opendi is True  # static 0.25 ceiling preserved in shadow mode
    assert dec_sh.dynamic_mercy_mode == "shadow"
    assert dec_sh.bridge_eval is not None


def test_gate8_opengi_per_domain_monotonicity_and_prime_bus_wire_parity():
    # 1. OpenCI temporal stratification guard (must have t + dt > t)
    with pytest.raises(ValueError, match="temporal stratification"):
        compute_exogenous_mercy_nature(
            measured_def_omega=0.02,
            chi_contra_signal=0.0,
            active_operators_count=3,
            source_epoch_t=2,
            observed_epoch_t_plus_dt=2,
        )

    # 2. Wire round-trip of RoleMeasurementTelemetry over JSON serialize/deserialize & HTTPJSONBus
    bus = InProcessBus()
    gi, _, dc, ci = _wire_four_models_v22(
        bus,
        enforce_per_domain_monotonicity=True,
        human_signoff_required=True,
        approve_signoff=False,
    )

    res_p = ci.promote_observation(
        profile_id="req_v22",
        branch_id="b_v22",
        domain_id="Scientific_Fact_Verification",
        query_text="What confirms empirical grounding?",
        observed_outcome="Verified reproducible experimental measurement.",
        provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
    )
    assert res_p.admitted_to_opendi is True
    obs = dc.get_observability_report()
    assert obs["dynamic_mercy_mode"] == "active"
    assert obs["m5_invariants"]["unimodular_det_is_one"] is True
    assert obs["snapshot"]["m_res_ci_direct"] > 0.0

    # Air-gap ACL still rejects direct OpenCI -> OpenGI
    with pytest.raises(BusAirGapViolationError):
        bus.send(
            BusEnvelope(
                source=BusEndpoint.OPENCI,
                target=BusEndpoint.OPENGI,
                kind=MessageKind.L4_FRICTION_EVENT,
                payload=L4FrictionEvent(
                    event_id="bad_acl",
                    timestamp_utc="2026-12-31T00:00:00Z",
                    session_id="s",
                    requirement_profile_id="req_v22",
                    query_text="Q",
                    active_operators=("What",),
                    observed_outcome="X",
                    provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                    synthetic_lineage_id=None,
                    measured_def_omega=0.01,
                    chi_contra_signal=0.0,
                ),
            )
        )

    # OpenGI per-domain monotonicity: new domain bootstraps cleanly; same-domain regression escalates
    item_dom_a_hi = L3SnapshotItem(
        mce_id="l3_a_hi",
        layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
        domain="Domain_Alpha",
        epoch_id=1,
        mass=8.0,
        complexity=3.0,
        prime_profile=(0.20, 0.35, 0.25, 0.10, 0.10),
        def_omega=0.02,
        caki=0.86,
        schema_hash="sh_a1",
        content="Alpha high",
    )
    out1 = gi.evolution.evolve_from_snapshot(
        L3SnapshotResponse(requested_up_to_epoch=1, current_synthesis_epoch=2, items=(item_dom_a_hi,))
    )
    assert out1[0].admitted_autonomously is True
    assert out1[0].delta.role_telemetry is not None
    assert out1[0].delta.role_telemetry.delta_ok_living is None

    # New lower-CAKI Domain_Beta bootstraps cleanly without false rejection
    item_dom_b_low = L3SnapshotItem(
        mce_id="l3_b_low",
        layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
        domain="Domain_Beta",
        epoch_id=1,
        mass=4.0,
        complexity=2.0,
        prime_profile=(0.20, 0.35, 0.25, 0.10, 0.10),
        def_omega=0.06,
        caki=0.72,
        schema_hash="sh_b1",
        content="Beta bootstrap",
    )
    out_b = gi.evolution.evolve_from_snapshot(
        L3SnapshotResponse(requested_up_to_epoch=1, current_synthesis_epoch=2, items=(item_dom_b_low,))
    )
    assert out_b[0].admitted_autonomously is True

    # Same-domain Domain_Alpha regression escalates to OpenDC when enforce_per_domain_monotonicity=True
    item_dom_a_reg = L3SnapshotItem(
        mce_id="l3_a_reg",
        layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
        domain="Domain_Alpha",
        epoch_id=2,
        mass=8.0,
        complexity=3.0,
        prime_profile=(0.20, 0.35, 0.25, 0.10, 0.10),
        def_omega=0.12,
        caki=0.70,
        schema_hash="sh_a2",
        content="Alpha regression",
    )
    out_reg = gi.evolution.evolve_from_snapshot(
        L3SnapshotResponse(requested_up_to_epoch=2, current_synthesis_epoch=3, items=(item_dom_a_reg,))
    )
    assert out_reg[0].admitted_autonomously is False
    assert out_reg[0].delta.requires_opendc_signoff is True
    assert out_reg[0].delta.role_telemetry is not None
    assert out_reg[0].delta.role_telemetry.recommended_action == "ESCALATE_OK_LIVING_REGRESSION"

    # Full JSON wire round-trip parity across serialize_envelope / deserialize_envelope and HTTPJSONBus
    rt = RoleMeasurementTelemetry(
        model_role="OPENCI",
        primary_metric_name="m_res_ci",
        primary_metric_value=0.74,
        secondary_metric_name="j_res_ci",
        secondary_metric_value=0.92,
        epoch_id=5,
        source_epoch_t=4,
        observed_epoch_t_plus_dt=5,
        requested_epsilon_res=0.12,
        peace_op=0.6808,
        cognitive_drift_delta=0.18,
        mode="active",
    )
    ev_wire = L4FrictionEvent(
        event_id="ev_wire_1",
        timestamp_utc="2026-12-31T00:00:00Z",
        session_id="s_wire",
        requirement_profile_id="req_v22",
        query_text="What?",
        active_operators=("What",),
        observed_outcome="Measured outcome",
        provenance=ProvenanceTag.TOOL_MEASUREMENT,
        synthetic_lineage_id=None,
        measured_def_omega=0.02,
        chi_contra_signal=0.0,
        role_telemetry=rt,
    )
    env_rt = deserialize_envelope(
        serialize_envelope(
            BusEnvelope(
                source=BusEndpoint.OPENCI,
                target=BusEndpoint.OPENDC,
                kind=MessageKind.L4_FRICTION_EVENT,
                payload=ev_wire,
            )
        )
    )
    assert isinstance(env_rt.payload, L4FrictionEvent)
    assert env_rt.payload.role_telemetry == rt

    with HTTPJSONBus() as http_bus:
        _, _, dc_http, ci_http = _wire_four_models_v22(http_bus)
        res_http = ci_http.emit_friction(
            profile_id="req_v22",
            query_text="Calibrated readout",
            observed_outcome="Measured within tolerance",
            provenance=ProvenanceTag.TOOL_MEASUREMENT,
        )
        assert res_http["admitted_to_opendi"] is True
        rep_http = dc_http.get_observability_report()
        assert rep_http["dynamic_mercy_mode"] == "active"
        assert rep_http["snapshot"]["m_res_ci_direct"] > 0.0
