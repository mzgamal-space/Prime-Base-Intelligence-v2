"""
Gate 3 (Full OpenGI + OpenDI Crystallization) Verification Suite:
  - Cold-start 0/11 session progression in OpenDI -> Corollary 4.1 contradiction erosion -> recovery -> 11/11
  - Reg residual blocker + strict OpenDC Human Ê Sign-Off enforcement -> L4 -> L3 crystallization (epoch 0 -> 1)
  - Stratified epoch-(t-1) OpenDI -> OpenGI snapshot handoff driving dynamic evolution (v0 -> v1)
  - VerifiedKnowledgeOracle missing-info HALT_MISSING_INFO detection in OpenDI (Comment 1)
  - OO-LLM-NN SuperPositionMCETrainer O(K) composition training for new knowledge over MCE Super Clusters (Comment 2)
"""

from __future__ import annotations

import numpy as np

from opendc import ExplicitTestSignOffProvider, OpenDCGovernor
from opendi import OpenDIEngine
from opengi import OpenGIEngine
from pbi_kernel import (
    CANONICAL_OP_NAMES,
    DEFAULT_V_INF_8,
    ConservationClass,
    DomainTypeSignature,
    InMemoryVerifiedKnowledgeOracle,
    KnowledgeLayer,
    MCEObject,
    PeerReviewEvidenceRecord,
    PrimeVector,
    StructuralConstraint,
)
from prime_bus import BusEndpoint, BusEnvelope, InProcessBus, L3SnapshotRequest, MessageKind


def test_gate3_opendi_0_to_11_progression_corollary41_recovery_and_l4_promotion():
    gi = OpenGIEngine()
    di = OpenDIEngine()
    strict_provider = ExplicitTestSignOffProvider(approve_all=False, approver_identity="dr_auditor")
    dc = OpenDCGovernor(human_signoff_required=True, signoff_provider=strict_provider)

    bus = InProcessBus()
    gi.attach_to_bus(bus)
    di.attach_to_bus(bus)
    dc.attach_to_bus(bus)

    branch_id = "topic_kirchhoff_consolidation"
    br = di.branches.get_or_create_branch(branch_id, domain="Resistor_Equilibrium")
    assert len(br.session.fulfilled_operators()) == 0  # Strictly 0/11 cold-start

    # Seed first 3 operators cleanly
    for op in ("What", "Where", "How"):
        di.branches.record_turn(
            branch_id=branch_id,
            query=f"{op} does resistor equilibrium conserve flux?",
            response_text=f"Verified {op} analysis grounded in Kirchhoff laws.",
            query_operators=(op,),
            answer_operator=op,
            order_score=0.95,
            knowledge_score=0.95,
            chi_contra=0.0,
            domain="Resistor_Equilibrium",
        )
    assert len(br.session.fulfilled_operators()) == 3
    caki_pre_contra = br.caki

    # Inject Corollary 4.1 contradiction -> erodes CAKI & fails Phi_comp
    di.branches.record_turn(
        branch_id=branch_id,
        query="Why does total flux diverge?",
        response_text="Contradictory claim: flux violates conservation.",
        query_operators=("Why",),
        answer_operator="Why",
        order_score=0.80,
        knowledge_score=0.35,
        chi_contra=0.45,
        domain="Resistor_Equilibrium",
    )
    ev_contra = br.session.evaluate(scope="full_11_operators")
    assert ev_contra.chi_contra > 0.0
    assert ev_contra.phi_comp_certified is False
    assert br.caki < caki_pre_contra

    # Resolve contradiction & fulfill all 11/11 canonical Q_omega operators
    di.branches.record_turn(
        branch_id=branch_id,
        query="Why does resistor equilibrium conserve flux?",
        response_text="Correction: Kirchhoff current law holds strictly at every node.",
        query_operators=("Why",),
        answer_operator="Why",
        order_score=0.96,
        knowledge_score=0.96,
        chi_contra=0.0,
        resolves_prior_contradiction=True,
        domain="Resistor_Equilibrium",
    )
    for op in CANONICAL_OP_NAMES:
        di.branches.record_turn(
            branch_id=branch_id,
            query=f"{op}: verified resistor invariant",
            response_text=f"Grounded verified {op} response.",
            query_operators=(op,),
            answer_operator=op,
            order_score=0.96,
            knowledge_score=0.96,
            chi_contra=0.0,
            domain="Resistor_Equilibrium",
        )
    assert len(br.session.fulfilled_operators()) == 11
    assert 0.82 < br.caki < DEFAULT_V_INF_8

    target_l3_sig = DomainTypeSignature(
        domain_id="Resistor_Equilibrium",
        prime_profile=(0.38, 0.30, 0.12, 0.10, 0.10),
        universe_level=0,
        conservation_class=ConservationClass.CONSERVATIVE_FLUX,
        constraints=frozenset(
            {
                StructuralConstraint("kirchhoff_current_law", True),
                StructuralConstraint("energy_minimizing", True),
                StructuralConstraint("acyclic_constraint_graph", True),
            }
        ),
    )

    # 1. Incomplete Reg closure -> blocked EVEN BEFORE Human Sign-Off
    incomplete_cand = DomainTypeSignature(
        domain_id="Resistor_Equilibrium",
        prime_profile=(0.38, 0.30, 0.12, 0.10, 0.10),
        universe_level=0,
        conservation_class=ConservationClass.CONSERVATIVE_FLUX,
        constraints=frozenset(
            {
                StructuralConstraint("kirchhoff_current_law", True),
                StructuralConstraint("energy_minimizing", True),
            }
        ),
    )
    out_reg_fail = di.propose_l4_promotion(
        branch_id=branch_id,
        candidate_sig=incomplete_cand,
        target_l3_sig=target_l3_sig,
        bus=bus,
        l3_reference_caki=0.80,
        human_signoff_required=True,
    )
    assert out_reg_fail.promoted is False
    assert any("Unresolved Reg residual obligations" in b for b in out_reg_fail.blockers)

    # 2. Full Reg closure + Denied Human Ê Sign-Off -> blocked
    complete_cand = target_l3_sig
    out_denied = di.propose_l4_promotion(
        branch_id=branch_id,
        candidate_sig=complete_cand,
        target_l3_sig=target_l3_sig,
        bus=bus,
        l3_reference_caki=0.80,
        human_signoff_required=True,
    )
    assert out_denied.promoted is False
    assert out_denied.signoff_certificate is not None
    assert out_denied.signoff_certificate.approved is False

    # 3. Full Reg closure + Approved OpenDC Human Ê Sign-Off -> crystallized L3 anchor + epoch advances 0 -> 1
    strict_provider.approve_all = True
    out_ok = di.propose_l4_promotion(
        branch_id=branch_id,
        candidate_sig=complete_cand,
        target_l3_sig=target_l3_sig,
        bus=bus,
        l3_reference_caki=0.80,
        human_signoff_required=True,
    )
    assert out_ok.promoted is True
    assert out_ok.new_l3_epoch == 1
    assert out_ok.crystallized_mce_id is not None
    assert out_ok.signoff_certificate is not None and out_ok.signoff_certificate.approved is True
    assert out_ok.signoff_certificate.is_phenomenal_human_authority is True

    # 4. Stratified OpenDI -> OpenGI snapshot handoff drives OpenGI dynamic evolution v0 -> v1
    snap_resp = bus.send(
        BusEnvelope(
            source=BusEndpoint.OPENGI,
            target=BusEndpoint.OPENDI,
            kind=MessageKind.L3_SNAPSHOT_READ_REQ,
            payload=L3SnapshotRequest(requested_up_to_epoch=1, requester=BusEndpoint.OPENGI),
            current_synthesis_epoch=di.mass_store.current_synthesis_epoch,
        )
    )
    assert snap_resp.current_synthesis_epoch == 2
    assert any(it.mce_id == out_ok.crystallized_mce_id and it.epoch_id == 1 for it in snap_resp.items)

    deltas, _, _ = gi.evolve_from_l3_snapshot(snap_resp, bus=bus)
    assert len(deltas) >= 1
    assert gi.archive.latest_version_id != "v0"


def test_gate3_opendi_oracle_missing_info_and_super_cluster_mce_training():
    oracle = InMemoryVerifiedKnowledgeOracle(
        records=[
            PeerReviewEvidenceRecord(
                record_id="arxiv:resistor_2026",
                source_type="PEER_REVIEW",
                domain_id="Resistor_Equilibrium",
                predicates_supported=frozenset({"kirchhoff_current_law", "energy_minimizing"}),
                confidence=0.97,
                verified=True,
            )
        ]
    )
    di = OpenDIEngine(oracle=oracle, super_cluster_dim=32)

    # 1. VerifiedKnowledgeOracle detects missing information cleanly (Comment 1)
    syn_miss = di.answer_and_synthesize(
        query="Why does the junction stabilize?",
        topic_id="topic_oracle_check",
        required_predicates=("kirchhoff_current_law", "unverified_boundary_datum"),
        use_hf_mask=False,
    )
    assert syn_miss.abstained is True
    assert syn_miss.missing_info_query is not None
    assert "unverified_boundary_datum" in syn_miss.missing_info_query.missing_predicates

    # 2. SuperPositionMCETrainer O(K) new-knowledge training + dynamic expansion (Comment 2)
    di._sync_mce_trainer()
    assert di.mce_trainer is not None
    k_init = len(di.mce_trainer.clusters)
    assert k_init >= 4

    rng = np.random.default_rng(314)
    X1 = rng.normal(size=(48, 32))
    c0, c1 = di.mce_trainer.clusters[0], di.mce_trainer.clusters[1]
    Y1 = 0.60 * c0.forward(X1) - 0.30 * c1.forward(X1)

    res1 = di.train_mce_super_cluster_for_new_knowledge("new_task_alpha", X1, Y1, max_steps=160, tol_mse=1e-6)
    assert res1.final_mse < 1e-4
    assert res1.param_reduction_ratio > 10.0

    # Crystallize a brand new L3 anchor and confirm SuperPositionMCETrainer dynamically adopts it
    di.mass_store.crystallize_l3_anchor(
        mce_id="l3_dynamic_super_cluster_5",
        domain="Cosmology_Harmonic",
        coord=np.array([0.26, 0.28, 0.24, 0.12, 0.10], dtype=np.float64),
        mass=9.0,
        complexity=5.0,
        prime_vector=PrimeVector(0.90, 0.92, 0.91, 0.88, 0.87),
        def_omega=0.01,
        caki=0.85,
        content="New crystallized L3 Cosmology Super Cluster.",
    )
    di._sync_mce_trainer()
    assert len(di.mce_trainer.clusters) == k_init + 1

    new_c = di.mce_trainer.clusters[-1]
    X2 = rng.normal(size=(48, 32))
    Y2 = 0.45 * c0.forward(X2) + 0.55 * new_c.forward(X2)
    res2 = di.train_mce_super_cluster_for_new_knowledge("new_task_beta", X2, Y2, max_steps=160, tol_mse=1e-6)
    assert res2.num_clusters == k_init + 1
    assert res2.final_mse < 1e-4

    # Task 1 remains accurate with zero forgetting after adding new MCE Super Cluster
    task1_mse_after = float(np.mean((di.mce_trainer.forward("new_task_alpha", X1) - Y1) ** 2))
    assert task1_mse_after < 1e-4
