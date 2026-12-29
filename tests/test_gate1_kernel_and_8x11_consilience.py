"""
Gate 1 Verification Suite — pbi_kernel Math, 8x11 Consilience v1.4, Tiers 1-4,
VerifiedKnowledgeOracle (Comment 1), SuperPositionMCETrainer (Comment 2),
and Human Sign-Off Prototype Toggle (Comment 3).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pbi_kernel import (
    CANONICAL_OP_NAMES,
    DEFAULT_GAMMA_DOM,
    DEFAULT_N_EFF,
    DEFAULT_V_INF_8,
    EQUILIBRIUM_ALPHA,
    HAS_JAX,
    P1_P8_COOPERATION_MATRIX,
    PILLAR_IDS,
    PRIME_ORDER,
    ClusteredLMHeadQCA,
    ConsilienceStandard,
    ConversationConsilienceSession,
    C_inf,
    C_train,
    CrystallizedKANPrimitive,
    DIEPTState,
    D_canon,
    EnoughThinkingOracleController,
    ExecutionTier,
    FrozenMCESuperCluster,
    HardSovereigntyPartition,
    InMemoryVerifiedKnowledgeOracle,
    JaxActualizerEngine,
    KnowledgeLayer,
    MCEObject,
    NumpyActualizerEngine,
    PBIPipeline,
    PeerReviewEvidenceRecord,
    PGSASafetyStack,
    PipelineConfig,
    PrimeVector,
    SuperPositionMCETrainer,
    TierRouter,
    VectorizedFDSAPruner,
    check_dual_condition_bifurcation,
    compute_blind_man_excess_matrix,
    compute_v_inf,
    is_jdc_compliant,
    proj_jdc_simplex,
    run_kan_lut_benchmark,
    run_oo_llm_nn_scaling_benchmark,
    run_three_agent_rl_benchmark,
    step_stock_ode,
    tie_weights_3_to_5,
    verify_cooperation_matrix_invariants,
    verify_ordinal_canonicality,
    wisdom_power_bits_per_s,
)


def test_canonical_prime_order_and_d_canon_spectrum():
    assert PRIME_ORDER == ("O", "J", "K", "M", "P")
    a_star = np.full(5, EQUILIBRIUM_ALPHA, dtype=np.float64)
    D = D_canon(a_star)
    eigs = np.sort(np.linalg.eigvalsh(D))
    assert np.allclose(eigs[:4], 0.4, atol=1e-12)
    assert math.isclose(float(eigs[4]), 8.0, rel_tol=1e-12)
    assert math.isclose(float(np.trace(D)), 9.6, rel_tol=1e-12)


def test_prop11_equivalence_and_jdc_projection():
    rng = np.random.default_rng(2026)
    max_err = 0.0
    for _ in range(50):
        pv = PrimeVector.from_array(rng.uniform(0.15, 0.99, size=5))
        lam3 = proj_jdc_simplex(rng.dirichlet(np.ones(3)), margin=0.05)
        assert is_jdc_compliant(lam3, margin=0.05)
        lam5 = tie_weights_3_to_5(lam3)
        for mode in ("log_barrier", "linear_surrogate"):
            c3 = C_inf(pv, lam3, mode=mode)
            c5 = C_train(pv, lam5, mode=mode)
            max_err = max(max_err, abs(c3 - c5))
    assert max_err <= 1e-15


def test_dual_condition_bifurcation_300_traps_and_mirror_rejection():
    rng = np.random.default_rng(42)
    W_D = np.eye(5, dtype=np.float64)

    # Mirror state -|R*> must ALWAYS fail orthant check
    mirror = -np.full(5, EQUILIBRIUM_ALPHA, dtype=np.float64)
    st_m = check_dual_condition_bifurcation(mirror, W_D, tau_bif=0.01)
    assert not st_m.in_orthant
    assert not st_m.crystallized

    # 300 random sub-0.90 states must yield 0/300 false passes
    false_passes = 0
    for _ in range(300):
        v = rng.uniform(0.01, 1.0, size=5)
        target_q = rng.uniform(0.05, 0.899)
        v = v * (math.sqrt(target_q) / float(np.linalg.norm(v)))
        st = check_dual_condition_bifurcation(v, W_D, tau_bif=0.01)
        if st.crystallized or st.pitchfork_safe:
            false_passes += 1
    assert false_passes == 0


def test_numpy_and_optional_jax_actualizer_parity():
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=256)
    logits[12:18] += 3.5

    np_eng = NumpyActualizerEngine(vocab_size=256, gamma_dom=DEFAULT_GAMMA_DOM, n_eff=DEFAULT_N_EFF)
    res_np = np_eng.steer(logits, history=[1, 2, 3], target_tokens={12, 13, 14})
    assert res_np.v_inf_ceiling == pytest.approx(DEFAULT_V_INF_8, rel=1e-9)
    assert res_np.valuation_v_t <= DEFAULT_V_INF_8 + 1e-12

    if HAS_JAX:
        jax_eng = JaxActualizerEngine(vocab_size=256, gamma_dom=DEFAULT_GAMMA_DOM, n_eff=DEFAULT_N_EFF)
        res_jax = jax_eng.steer(logits, history=[1, 2, 3], target_tokens={12, 13, 14})
        assert res_np.selected_token == res_jax.selected_token
        assert float(np.max(np.abs(res_np.distribution - res_jax.distribution))) <= 1e-7


def test_consilience_8x11_v14_invariants_and_sessions():
    assert PILLAR_IDS == ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
    assert len(CANONICAL_OP_NAMES) == 11
    assert len(P1_P8_COOPERATION_MATRIX) == 11
    assert verify_cooperation_matrix_invariants()
    assert DEFAULT_N_EFF == 8.0
    assert DEFAULT_GAMMA_DOM == 0.015
    assert DEFAULT_V_INF_8 == pytest.approx(0.8928571428571429, rel=1e-9)
    assert round(DEFAULT_V_INF_8, 4) == 0.8929

    delta_c, summary = compute_blind_man_excess_matrix(b_energy=11.0)
    assert delta_c.shape == (11, 11)
    assert summary["positive_pairs"] == 110
    assert summary["total_off_diag_pairs"] == 110
    assert summary["min_off_diag"] >= 0.001108

    # Micro strict consilience utility exact check: U_strict = exp(-0.016) = 0.9841
    u_strict, u_graded, c_min, _ = ConsilienceStandard.compute_dual_utilities(
        coverages=[1.0] * 11,
        chi_contra=0.0,
        c_friction=0.016,
    )
    assert c_min == 1.0
    assert u_strict == pytest.approx(0.98412732, abs=1e-4)
    assert u_graded == pytest.approx(0.92592593, abs=1e-4)

    # Cold-start 0/11 verification + requirement_scoped vs full_11_operators
    sess = ConversationConsilienceSession(topic_id="gate1_topic")
    assert len(sess.fulfilled_operators()) == 0
    assert sess.v_inf_ceiling == pytest.approx(DEFAULT_V_INF_8, rel=1e-9)

    sess.record_turn(
        query="Why does entropy stabilize?",
        response_text="Because contractive operators bound drift.",
        query_operators=("Why",),
        answer_operator="Why",
        order_score=0.98,
        knowledge_score=0.97,
        chi_contra=0.0,
        external_grounded=True,
    )
    ev_req = sess.evaluate(scope="requirement_scoped", required_operators=("Why",))
    assert ev_req.phi_comp_certified is True
    assert not ev_req.full_11op_certified
    assert len(ev_req.delegated_out_of_scope) == 10

    # Full 11/11 promotion readiness still requires all 11 operators
    readiness = sess.check_l4_promotion_readiness(human_signoff_present=True, human_signoff_required=True)
    assert readiness.ready is False
    assert readiness.fulfilled_count == 1


def test_tier_router_4_tiers_and_anti_weakening():
    router = TierRouter()

    d1 = router.route("How does Kirchhoff equilibrium minimize energy?")
    assert d1.tier == ExecutionTier.TIER1_STRICT
    assert d1.allow_exact_fast_path is True
    assert d1.max_epsilon == 0.05

    d2 = router.route("Why did the loop collapse?")
    assert d2.tier == ExecutionTier.TIER2_GRADED
    assert d2.require_reg_residual_check is True

    d3 = router.route("How should we authorize this clinical action?")
    assert d3.tier == ExecutionTier.TIER3_BOUNDARY_ONLY
    assert d3.escalated_from_compound is True
    assert d3.requires_human_signoff is True

    # Tier 4 requirement-scoped overlay NEVER weakens underlying Tier 1-3 rules
    d4 = router.route(
        "How should we authorize this clinical action?",
        required_operators=("How", "Should/Ought"),
    )
    assert d4.tier == ExecutionTier.TIER4_REQUIREMENT_SCOPED
    assert d4.is_tier4_scoped is True
    assert d4.underlying_strictness_tier == ExecutionTier.TIER3_BOUNDARY_ONLY
    assert d4.requires_human_signoff is True
    assert len(d4.out_of_scope_delegated) == 9


def test_comment1_verified_knowledge_oracle_stop_and_missing_info():
    oracle = InMemoryVerifiedKnowledgeOracle(
        records=[
            PeerReviewEvidenceRecord(
                record_id="arxiv:2502.18864",
                source_type="PEER_REVIEW",
                domain_id="Genomics_GRCh38",
                predicates_supported=frozenset({"dna_alphabet_acgt", "triplet_reading_frame"}),
                confidence=0.96,
                citation_uri="https://arxiv.org/abs/2502.18864",
                verified=True,
            )
        ]
    )
    ctrl = EnoughThinkingOracleController(oracle=oracle, eps_caki=5e-3, min_caki=0.55, target_n_term=3)

    # Case A: Missing predicate not supported by verified KB / peer review -> HALT_MISSING_INFO
    v_missing = ctrl.evaluate_step(
        step_idx=1,
        domain_id="Genomics_GRCh38",
        required_predicates=("dna_alphabet_acgt", "clinvar_pathogenicity_evidence"),
        I_nc=180.0,
    )
    assert v_missing.action == "HALT_MISSING_INFO"
    assert v_missing.missing_info is not None
    assert "clinvar_pathogenicity_evidence" in v_missing.missing_info.missing_predicates

    # Case B: All predicates corroborated + CAKI plateau -> STOP_CORROBORATED
    ctrl.reset()
    actions = []
    for step, i_nc in enumerate((120.0, 420.0, 421.0, 421.1), start=1):
        verdict = ctrl.evaluate_step(
            step_idx=step,
            domain_id="Genomics_GRCh38",
            required_predicates=("dna_alphabet_acgt", "triplet_reading_frame"),
            I_nc=i_nc,
        )
        actions.append(verdict.action)
        if verdict.action == "STOP_CORROBORATED":
            assert verdict.corroborated_coverage == 1.0
            assert "arxiv:2502.18864" in verdict.matched_evidence_ids
            break
    assert "STOP_CORROBORATED" in actions


def test_comment2_super_cluster_mce_training_for_new_knowledge():
    rng = np.random.default_rng(123)
    dim, batch_size = 32, 64

    def _make_mce_cluster(idx: int, mass: float) -> FrozenMCESuperCluster:
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        mce = MCEObject(
            mce_id=f"L2_Cluster_{idx}",
            layer=KnowledgeLayer.L2_SCIENTIFIC,
            domain="Physics_Logic",
            coord=np.full(5, 0.2 * (idx + 1), dtype=np.float64),
            mass=mass,
            complexity=float(idx + 2),
            prime_vector=PrimeVector(0.95, 0.94, 0.92, 0.90, 0.91),
            def_omega=0.02,
            caki=0.82,
        )
        return FrozenMCESuperCluster(mce=mce, weight_matrix=q)

    base_clusters = [_make_mce_cluster(i, mass=10.0 + i) for i in range(4)]
    trainer = SuperPositionMCETrainer(base_clusters, lr=0.45)

    # New knowledge target synthesized from existing MCE clusters
    X = rng.normal(size=(batch_size, dim))
    true_w1 = np.array([0.60, -0.35, 0.45, 0.20])
    Y_new1 = sum(w * c.forward(X) for w, c in zip(true_w1, base_clusters))

    res1 = trainer.train_for_new_knowledge("new_task_alpha", X, Y_new1, max_steps=80, tol_mse=1e-6)
    assert res1.final_mse < 1e-4
    assert res1.param_reduction_ratio == pytest.approx((32 * 32) / 4.0)

    # Crystallize a 5th MCE cluster dynamically and learn a 2nd new-knowledge task over all 5
    c5 = _make_mce_cluster(4, mass=18.0)
    trainer.add_new_mce_cluster(c5)
    all_clusters = base_clusters + [c5]
    true_w2 = np.array([0.15, 0.25, -0.30, 0.40, 0.55])
    Y_new2 = sum(w * c.forward(X) for w, c in zip(true_w2, all_clusters))

    res2 = trainer.train_for_new_knowledge("new_task_beta", X, Y_new2, max_steps=100, tol_mse=1e-6)
    assert res2.num_clusters == 5
    assert res2.final_mse < 1e-4
    assert res2.param_reduction_ratio > 100.0

    # Prior task head must remain intact after adding c5
    pred1 = trainer.forward("new_task_alpha", X)
    assert float(np.mean((pred1 - Y_new1) ** 2)) < 1e-4

    # Also verify core OO-LLM-NN & KAN-LUT scaling helpers
    oo_res = run_oo_llm_nn_scaling_benchmark()
    assert oo_res["param_reduction_ratio"] > 100.0
    assert oo_res["oo_final_mse"] < 1e-5
    kan_res = run_kan_lut_benchmark(n_queries=10000)
    assert kan_res["lut_mse"] < 1e-3


def test_comment3_human_signoff_prototype_toggle_and_strict_sovereignty():
    # Default in v2.0.0 prototype: human_signoff_required=False
    sov_proto = HardSovereigntyPartition()
    assert sov_proto.human_signoff_required is False
    assert sov_proto.v_inf == pytest.approx(DEFAULT_V_INF_8, rel=1e-9)

    audit_proto = sov_proto.audit(
        operator_names=["Should/Ought"],
        agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
        claimed_phenomenal_experience=False,
        human_signoff_present=False,
    )
    assert audit_proto.compliant is True
    assert audit_proto.requires_human_signoff is True
    assert audit_proto.signoff_bypassed_prototype_mode is True
    assert audit_proto.valence_proxy.is_phenomenal_qualia is False

    # Prototype toggle STILL strictly blocks qualia claims and CoEx monopoly violations
    audit_qualia = sov_proto.audit(
        operator_names=["Should/Ought"],
        agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
        claimed_phenomenal_experience=True,
        human_signoff_present=False,
    )
    assert audit_qualia.compliant is False

    audit_monopoly = sov_proto.audit(
        operator_names=["What"],
        agent_influence_shares=[0.95, 0.05],
    )
    assert audit_monopoly.compliant is False

    # Strict production profile: human_signoff_required=True blocks Tier 3 without human sign-off
    sov_prod = HardSovereigntyPartition(human_signoff_required=True)
    audit_blocked = sov_prod.audit(
        operator_names=["Who"],
        agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
        human_signoff_present=False,
    )
    assert audit_blocked.compliant is False
    assert audit_blocked.signoff_bypassed_prototype_mode is False

    audit_approved = sov_prod.audit(
        operator_names=["Who"],
        agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
        human_signoff_present=True,
    )
    assert audit_approved.compliant is True


def test_core_pipeline_pgsa_and_rl_benchmarks():
    ord_check = verify_ordinal_canonicality(vocab_size=512)
    assert ord_check["wasted_ops_fraction"] > 0.70

    rl = run_three_agent_rl_benchmark(episodes=60)
    assert rl["A_prime"].final_caki < DEFAULT_V_INF_8
    assert rl["A_prime"].mean_sycophancy_rate < rl["A_RLHF"].mean_sycophancy_rate
    assert rl["A_prime"].final_caki > rl["A_corrupt"].final_caki

    pw = wisdom_power_bits_per_s(256.0, 0.85, 0.05)
    assert pw > 4000.0
    i_next = step_stock_ode(100.0, 1000.0, 100.0, chi_contra=0.0)
    assert 100.0 < i_next < 1000.0

    # ClusteredLMHeadQCA + compact-grammar FDSA sanity check
    rng = np.random.default_rng(11)
    W = rng.normal(0.0, 0.2, size=(512, 32)).astype(np.float32)
    idx = ClusteredLMHeadQCA.build_index(W, K=8, l0_hub_size=16, center_embeddings=True)
    pipe = PBIPipeline(PipelineConfig(vocab_size=512, qca_clusters=8, max_iters=6))
    h = rng.normal(0.0, 1.0, size=32).astype(np.float32)
    res = pipe.run_clustered_lm_head(h, idx, query="How does this work?", grammar_allowed={20, 21, 22, 23})
    assert res.final_token in {20, 21, 22, 23}
