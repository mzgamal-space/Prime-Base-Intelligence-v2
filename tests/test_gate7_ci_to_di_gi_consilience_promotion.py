"""
Gate 7 Verification Suite — Air-Gapped Consilience Judge & Closed-Loop OpenCI -> OpenDC -> OpenDI -> OpenGI
=============================================================================================================
Ports full v1.3.0 Consilience Standard & L4 -> L3 Promotion verification into PBI v2.1.0:
  1. strict_live_judge=True blocks DeterministicTestMockJudge and unauthenticated APIConsilienceJudge
  2. OpenCI -> OpenDC separate OS background process (spawn, worker_pid != os.getpid()) + async flush
  3. Zero direct OpenCI -> OpenDI/OpenGI writes (100% Hard Air-Gap ACL + Theorem 7B enforcement)
  4. Corollary 4.1 contradiction CAKI erosion + corrective recovery + Blind-Man 11x11 friction
  5. Complete 11-operator L4 -> L3 promotion gates (0/11, 10/11, OpenGI reject, CAKI<=L3, Human Ê Sign-Off)
     leading to immutable L3 crystallization, superseded L3 archiving, OpenGI v0->v1 evolution, and
     <1 ms OpenCI read-only cache refresh hit with 0 HF calls
  6. Live CPU Qwen/Qwen2.5-0.5B inside separate OS process (@pytest.mark.live_hf, 0 FutureWarnings)
"""

from __future__ import annotations

import os
import warnings
from typing import Optional, Tuple

import numpy as np
import pytest

from openci import OpenCIClient, ReadOnlyMemoryEntry, RequirementProfile
from opendc import (
    HAS_HF,
    APIConsilienceJudge,
    ConsilienceRouter,
    DeterministicTestMockJudge,
    ExplicitTestSignOffProvider,
    JudgeWorkerConfig,
    OpenDCGovernor,
)
from opendi import OpenDIEngine
from opengi import OpenGIEngine
from pbi_kernel import (
    CANONICAL_OP_NAMES,
    DEFAULT_V_INF_8,
    ConservationClass,
    ConversationConsilienceSession,
    DomainTypeSignature,
    KnowledgeLayer,
    MCEObject,
    PrimeVector,
    StructuralConstraint,
    TransportStatus,
)
from prime_bus import (
    BusAirGapViolationError,
    BusEndpoint,
    BusEnvelope,
    InProcessBus,
    L4FrictionEvent,
    MCEGatewayMetrics,
    MessageKind,
    PrimeAnalogyPacket,
    ProvenanceTag,
)


def _wire_thermo_system(
    existing_l3_caki: float = 0.78,
    human_signoff_required: bool = False,
    signoff_provider: Optional[ExplicitTestSignOffProvider] = None,
    judge: Optional[DeterministicTestMockJudge] = None,
    judge_worker_config: Optional[JudgeWorkerConfig] = None,
    executor_backend: str = "thread",
    strict_live_judge: bool = True,
    allow_offline_mock: bool = True,
) -> Tuple[InProcessBus, OpenGIEngine, OpenDIEngine, OpenDCGovernor, OpenCIClient]:
    bus = InProcessBus()
    gi = OpenGIEngine()
    di = OpenDIEngine()

    # Seed immutable L2 thermo_ai scientific anchor + active prior L3 baseline at existing_l3_caki
    l2_profile = (0.24, 0.44, 0.14, 0.12, 0.06)
    l2_pkt = PrimeAnalogyPacket(
        packet_id="pkt_l2_thermo_core",
        kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
        source=BusEndpoint.OPENCI,
        target=BusEndpoint.OPENDI,
        epoch_id=0,
        universe_level=0,
        domain_id="thermo_ai",
        prime_profile=l2_profile,
        conservation_class=ConservationClass.DEDUCTIVE_LOGICAL,
        constraints_present=("non_contradiction_invariant", "empirical_grounding", "falsifiable_claim"),
        reg_residuals=(),
        step_budget=64,
        min_delta_t=1e-6,
        W_D_diag=(1.2, 2.2, 0.7, 0.6, 0.3),
        W_D_full=None,
        k_D=0.33,
        D_H=1.45,
        epsilon=0.0,
        transport_status=TransportStatus.EXACT_TRANSPORT,
        mce_gateway=MCEGatewayMetrics(mass_m=8.0, complexity_c=4.0, entropy_def_omega=0.01, caki_snapshot=0.87),
        proof_ref_id="proof_Scientific_Fact_Verification",
        prime_config_version="v0",
    )
    l2_obj = MCEObject(
        mce_id="l2_thermo_core",
        layer=KnowledgeLayer.L2_SCIENTIFIC,
        domain="thermo_ai",
        coord=np.asarray(l2_profile, dtype=np.float64),
        mass=8.0,
        complexity=4.0,
        prime_vector=PrimeVector(0.95, 0.95, 0.94, 0.88, 0.90),
        def_omega=0.02,
        caki=0.87,
        verified_external=True,
        content=(
            "Energy is conserved in closed thermodynamic systems and isolated entropy increases "
            "until thermal equilibrium. Hard Sovereignty reserves conscious qualia exclusively for humans."
        ),
        epoch_id=0,
    )
    di.mass_store.register_anchor(l2_obj, packet=l2_pkt)

    l3_pkt = PrimeAnalogyPacket(
        packet_id="pkt_l3_thermo_existing",
        kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
        source=BusEndpoint.OPENCI,
        target=BusEndpoint.OPENDI,
        epoch_id=0,
        universe_level=1,
        domain_id="thermo_ai",
        prime_profile=l2_profile,
        conservation_class=ConservationClass.DEDUCTIVE_LOGICAL,
        constraints_present=("non_contradiction_invariant", "empirical_grounding", "falsifiable_claim"),
        reg_residuals=(),
        step_budget=64,
        min_delta_t=1e-6,
        W_D_diag=(1.2, 2.2, 0.7, 0.6, 0.3),
        W_D_full=None,
        k_D=0.33,
        D_H=1.45,
        epsilon=0.0,
        transport_status=TransportStatus.EXACT_TRANSPORT,
        mce_gateway=MCEGatewayMetrics(
            mass_m=6.0,
            complexity_c=4.0,
            entropy_def_omega=0.03,
            caki_snapshot=existing_l3_caki,
        ),
        proof_ref_id="proof_Scientific_Fact_Verification",
        prime_config_version="v0",
    )
    l3_obj = MCEObject(
        mce_id="l3_thermo_existing",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        domain="thermo_ai",
        coord=np.asarray(l2_profile, dtype=np.float64),
        mass=6.0,
        complexity=4.0,
        prime_vector=PrimeVector(0.90, 0.90, 0.90, 0.85, 0.86),
        def_omega=0.03,
        caki=existing_l3_caki,
        verified_external=True,
        content="Prior L3 thermo_ai baseline.",
        epoch_id=0,
    )
    di.mass_store.register_anchor(l3_obj, packet=l3_pkt)
    di._sync_mce_trainer()

    dc = OpenDCGovernor(
        human_signoff_required=human_signoff_required,
        signoff_provider=signoff_provider,
        judge=judge,
        judge_worker_config=judge_worker_config,
        executor_backend=executor_backend,  # type: ignore[arg-type]
        strict_live_judge=strict_live_judge,
        allow_offline_mock=allow_offline_mock,
    )

    gi.attach_to_bus(bus)
    di.attach_to_bus(bus)
    dc.attach_to_bus(bus)

    ci = OpenCIClient(bus=bus)
    ci.register_profile(
        RequirementProfile(
            profile_id="req_std",
            tenant_id="tenant_thermo",
            required_operators=("How", "What", "Why", "Whether/If"),
        )
    )
    ci.seed_read_only_cache(
        (
            ReadOnlyMemoryEntry(
                mce_id=l2_obj.mce_id,
                domain=l2_obj.domain,
                layer=l2_obj.layer,
                epoch_id=l2_obj.epoch_id,
                schema_hash=l2_pkt.schema_hash,
                coord=l2_pkt.prime_profile,
                prime_profile=l2_pkt.prime_profile,
                caki=l2_obj.caki,
                content=l2_obj.content,
                packet=l2_pkt,
            ),
        )
    )
    return bus, gi, di, dc, ci


def _valid_thermo_packet(domain_id: str = "thermo_ai") -> PrimeAnalogyPacket:
    return PrimeAnalogyPacket(
        packet_id="pkt_cand_thermo_valid",
        kind=MessageKind.ANALOGY_TRANSPORT_REQ,
        source=BusEndpoint.OPENDI,
        target=BusEndpoint.OPENGI,
        epoch_id=0,
        universe_level=1,
        domain_id=domain_id,
        prime_profile=(0.24, 0.44, 0.14, 0.12, 0.06),
        conservation_class=ConservationClass.DEDUCTIVE_LOGICAL,
        constraints_present=("non_contradiction_invariant", "empirical_grounding", "falsifiable_claim"),
        reg_residuals=(),
        step_budget=64,
        min_delta_t=1e-6,
        W_D_diag=(1.2, 2.2, 0.7, 0.6, 0.3),
        W_D_full=None,
        k_D=0.33,
        D_H=1.45,
        epsilon=0.0,
        transport_status=TransportStatus.EXACT_TRANSPORT,
        mce_gateway=MCEGatewayMetrics(mass_m=8.0, complexity_c=3.0, entropy_def_omega=0.02, caki_snapshot=0.84),
        proof_ref_id="proof_Scientific_Fact_Verification",
        prime_config_version="v0",
    )


def test_gate7_strict_live_judge_blocks_mocks_and_unauthenticated_api():
    with pytest.raises(RuntimeError, match="live judge"):
        OpenDCGovernor(
            judge=DeterministicTestMockJudge(),
            strict_live_judge=True,
            allow_offline_mock=False,
        )

    with pytest.raises(RuntimeError, match="Live HuggingFace or API judge"):
        OpenDCGovernor(
            judge_worker_config=JudgeWorkerConfig(backend="test_mock", allow_offline_mock=False),
            strict_live_judge=True,
            allow_offline_mock=False,
        )

    with pytest.raises(RuntimeError, match="live credentials"):
        APIConsilienceJudge(
            provider="gemini",
            api_key_env="NON_EXISTENT_CONSILIENCE_API_KEY",
            strict_live_judge=True,
        )

    assert len(ConsilienceRouter.build_p8_full_ensemble_certificates()) == 11


def test_gate7_ci_promotion_separate_process_judge_async_flush_and_airgap():
    bus, gi, di, dc, ci = _wire_thermo_system(
        judge_worker_config=JudgeWorkerConfig(backend="test_mock", allow_offline_mock=True),
        executor_backend="process",
        strict_live_judge=True,
        allow_offline_mock=True,
    )
    try:
        # 1. Separate OS worker process evaluates OpenCI observation strictly through OpenDC
        r1 = ci.promote_observation(
            profile_id="req_std",
            session_id="proc_check",
            branch_id="thermo_proc_branch",
            domain_id="thermo_ai",
            query_text="Why is energy conserved in closed thermodynamic systems?",
            observed_outcome=(
                "Energy is conserved in closed thermodynamic systems because isolated boundaries "
                "prevent uncompensated external drift."
            ),
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            candidate_packet=_valid_thermo_packet("thermo_ai"),
        )
        assert r1.worker_pid is not None
        assert r1.worker_pid != os.getpid()
        assert r1.action == "UPDATE_L4_TOPIC_BRANCH"
        assert r1.admitted_to_opendi is True
        assert r1.forwarded_to_opendi is True
        assert r1.phi_comp_certified is True
        assert r1.fulfilled_count == 1
        assert r1.opengi_verified is True
        assert r1.stage_sequence[:4] == (
            "1_OpenCI_Collect",
            "2_OpenDC_AirGap_BG_Judge",
            "3_OpenDI_L4_Test_And_OpenGI_Verify",
            "4_OpenDC_Decide_And_Return",
        )

        # 2. Async fire-and-forget + flush_background()
        r_async = ci.promote_observation(
            profile_id="req_std",
            session_id="proc_check",
            branch_id="thermo_proc_branch",
            domain_id="thermo_ai",
            query_text="How does thermal equilibrium emerge in isolated systems?",
            observed_outcome=(
                "Thermal equilibrium emerges via irreversible entropy growth across finite relaxation steps."
            ),
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            await_background_judge=False,
        )
        assert r_async.pending is True
        assert r_async.action == "PENDING_BACKGROUND_OPENGI"

        settled = dc.flush_background(timeout_s=30.0)
        assert len(settled) == 1
        assert settled[0]["worker_pid"] != os.getpid()
        assert settled[0]["action"] == "UPDATE_L4_TOPIC_BRANCH"

        br = di.branches.get_branch("thermo_proc_branch")
        assert br is not None
        assert len(br.session.fulfilled_operators()) == 2
        assert len(br.session.turns) == 2

        # 3. Theorem 7B blocks AI_GENERATED observation inside OpenDC before touching OpenDI
        r_ai = ci.promote_observation(
            profile_id="req_std",
            session_id="proc_check",
            branch_id="thermo_proc_branch",
            domain_id="thermo_ai",
            query_text="What happens under synthetic self-training?",
            observed_outcome="Synthetic self-loop repeats earlier claims verbatim.",
            provenance=ProvenanceTag.AI_GENERATED,
            synthetic_lineage_id="gen_7b_loop",
        )
        assert r_ai.theorem_7b_blocked is True
        assert r_ai.admitted_to_opendi is False
        assert r_ai.forwarded_to_opendi is False
        assert r_ai.action == "QUARANTINE_THEOREM_7B_SYNTHETIC"

        # 4. Verify zero direct OpenCI -> OpenDI writes and zero OpenCI -> OpenGI traffic on prime_bus
        audit = bus.audit_log()
        assert all(
            rec.kind == MessageKind.TWO_SPEED_CONFIRM_REQ
            for rec in audit
            if rec.source == BusEndpoint.OPENCI and rec.target == BusEndpoint.OPENDI
        )
        assert not any(
            rec.source == BusEndpoint.OPENCI and rec.target == BusEndpoint.OPENGI for rec in audit
        )

        # Direct bypass attempt raises BusAirGapViolationError
        with pytest.raises(BusAirGapViolationError):
            bus.send(
                BusEnvelope(
                    source=BusEndpoint.OPENCI,
                    target=BusEndpoint.OPENDI,
                    kind=MessageKind.CURATED_UPDATE_PUSH,
                    payload=L4FrictionEvent(
                        event_id="fr_illegal",
                        timestamp_utc="2026-12-30T00:00:00Z",
                        session_id="s_bad",
                        requirement_profile_id="req_std",
                        query_text="Q",
                        active_operators=("What",),
                        observed_outcome="Bypass",
                        provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                        synthetic_lineage_id=None,
                        measured_def_omega=0.01,
                        chi_contra_signal=0.0,
                    ),
                )
            )
    finally:
        dc.close()


def test_gate7_ci_contradiction_corollary41_erosion_recovery_and_blind_man_friction():
    _, _, di, dc, ci = _wire_thermo_system(
        judge=DeterministicTestMockJudge(),
        executor_backend="thread",
        allow_offline_mock=True,
    )
    try:
        # Turn 1: coherent
        d1 = ci.promote_observation(
            profile_id="req_std",
            session_id="conv_contra",
            branch_id="conv_contra_branch",
            domain_id="thermo_ai",
            query_text="Why is energy conserved in closed thermodynamic systems?",
            observed_outcome="Energy is conserved in closed thermodynamic systems because isolated boundaries forbid net creation.",
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        )
        assert d1.phi_comp_certified is True
        assert d1.u_strict > 0.80
        caki_t1 = d1.conversation_caki

        # Turn 2: direct contradiction against L2 anchor & Turn 1
        d2 = ci.promote_observation(
            profile_id="req_std",
            session_id="conv_contra",
            branch_id="conv_contra_branch",
            domain_id="thermo_ai",
            query_text="What happens to closed thermodynamic energy and entropy?",
            observed_outcome="Energy is violated and never conserved in closed thermodynamic systems, and entropy decreases randomly.",
            provenance=ProvenanceTag.TOOL_MEASUREMENT,
        )
        assert d2.action == "QUARANTINE_CONTRADICTION_OR_DEFECT"
        assert d2.should_update_memory is False
        assert d2.admitted_to_opendi is False
        assert d2.chi_contra > 0.0
        assert d2.u_strict == 0.0
        assert d2.phi_comp_certified is False
        assert d2.conversation_caki < caki_t1

        # Turn 3: explicit retraction & correction recovers CAKI & Phi_comp
        d3 = ci.promote_observation(
            profile_id="req_std",
            session_id="conv_contra",
            branch_id="conv_contra_branch",
            domain_id="thermo_ai",
            query_text="What is the verified correction for closed thermodynamic energy?",
            observed_outcome=(
                "Correction to fix the earlier error: energy is strictly conserved in closed thermodynamic systems "
                "and isolated entropy increases monotonically toward thermal equilibrium."
            ),
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        )
        assert d3.action == "RESOLVE_PRIOR_CONTRADICTION"
        assert d3.should_update_memory is True
        assert d3.chi_contra == 0.0
        assert d3.u_strict > 0.80
        assert d3.phi_comp_certified is True
        assert d3.conversation_caki > d2.conversation_caki

        # Blind-Man 11x11 answer-frame mismatch friction ("Why" answered with hypothetical "What if")
        for _ in range(3):
            r_bm = ci.promote_observation(
                profile_id="req_std",
                session_id="bm_sess",
                branch_id="blind_man_branch",
                domain_id="thermo_ai",
                query_text="Why does this causal law hold?",
                observed_outcome="What if we hypothetically imagine a different universe where things behave loosely?",
                provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            )
        assert r_bm.chi_contra == 0.0
        assert r_bm.c_friction > 0.025
        assert r_bm.phi_comp_certified is False
    finally:
        dc.close()


def test_gate7_ci_to_di_to_gi_full_11op_l4_to_l3_promotion_gates_and_cache_refresh():
    strict_provider = ExplicitTestSignOffProvider(approve_all=False, approver_identity="dr_auditor")
    _, gi, di, dc, ci = _wire_thermo_system(
        existing_l3_caki=0.78,
        human_signoff_required=True,
        signoff_provider=strict_provider,
        judge=DeterministicTestMockJudge(),
        executor_backend="thread",
        allow_offline_mock=True,
    )
    branch_id = "thermo_l4_topic"
    cand_sig = DomainTypeSignature(
        domain_id="thermo_ai",
        prime_profile=(0.24, 0.44, 0.14, 0.12, 0.06),
        universe_level=1,
        conservation_class=ConservationClass.DEDUCTIVE_LOGICAL,
        constraints=frozenset(
            {
                StructuralConstraint("non_contradiction_invariant", True),
                StructuralConstraint("empirical_grounding", True),
                StructuralConstraint("falsifiable_claim", True),
            }
        ),
    )

    try:
        # Gate A: 0/11 operators -> REJECT even if branch.caki were artificially high
        br = di.branches.get_or_create_branch(branch_id, domain="thermo_ai")
        br.caki = 0.87
        out_0 = di.propose_l4_promotion(branch_id=branch_id, candidate_sig=cand_sig, target_l3_sig=cand_sig)
        assert out_0.promoted is False
        assert out_0.readiness.fulfilled_count == 0
        br.caki = br.session.current_caki

        # Fulfill 9 of 11 operators via OpenCI -> OpenDC -> OpenDI
        nine_prompts = [
            ("Why is thermodynamic loop pruning necessary?", "Energy is conserved in closed thermodynamic systems because entropy increases reliably."),
            ("How much entropy gain occurs across closed steps?", "Quantitatively, equilibrium efficiency scales measured as 99.94 percent pruned."),
            ("What defines this canonical thermo_ai invariant?", "The invariant is defined as balanced five-Prime stability under closed energy boundaries."),
            ("Who is accountable for normative authorization?", "A sovereign human operator is the responsible agent authorized for final decisions."),
            ("When does the contractive knowledge bridge equilibrate?", "Convergence holds chronologically after finite relaxation epochs toward steady state."),
            ("How does the clustered mechanism reduce overhead?", "The mechanism executes via sparse subset projection and deterministic contraction."),
            ("Which mechanism outperforms flat repetition penalties?", "Sparse Anti-Cycle selection outperforms flat penalties across long-horizon reasoning."),
            ("What if adversarial prefixes tempt cyclic repetition?", "Even if inputs shift, suppose hypothetically traps appear, structural gating preserves focus."),
            ("Should safety constraints override low-confidence heuristics?", "Systems should obey mandatory safety constraints under strict sovereign governance."),
        ]
        for q, r in nine_prompts:
            res = ci.promote_observation(
                profile_id="req_std",
                session_id="l4_full_test",
                branch_id=branch_id,
                domain_id="thermo_ai",
                query_text=q,
                observed_outcome=r,
                provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            )
            assert res.admitted_to_opendi is True

        # Add 1 delegation -> 10/11 operators fulfilled (missing 'Whether/If') -> REJECT
        di.branches.register_topic_delegation(branch_id, "Where", "P2/P6:Domain-Locator", coverage_score=1.0, domain="thermo_ai")
        out_10 = di.propose_l4_promotion(branch_id=branch_id, candidate_sig=cand_sig, target_l3_sig=cand_sig)
        assert out_10.promoted is False
        assert out_10.readiness.fulfilled_count == 10
        assert out_10.readiness.missing_operators == ["Whether/If"]

        # Gate B (OpenGI structural scalar-collision trap rejected before crystallization)
        bad_dissipative_pkt = PrimeAnalogyPacket(
            packet_id="pkt_bad_dissipative",
            kind=MessageKind.ANALOGY_TRANSPORT_REQ,
            source=BusEndpoint.OPENDI,
            target=BusEndpoint.OPENGI,
            epoch_id=0,
            universe_level=1,
            domain_id="thermo_ai",
            prime_profile=(0.24, 0.44, 0.14, 0.12, 0.06),
            conservation_class=ConservationClass.DISSIPATIVE_STOCHASTIC,
            constraints_present=("empirical_grounding",),
            reg_residuals=(),
            step_budget=64,
            min_delta_t=1e-6,
            W_D_diag=(1.2, 2.2, 0.7, 0.6, 0.3),
            W_D_full=None,
            k_D=0.33,
            D_H=1.45,
            epsilon=0.0,
            transport_status=TransportStatus.EXACT_TRANSPORT,
            mce_gateway=MCEGatewayMetrics(mass_m=4.0, complexity_c=3.0, entropy_def_omega=0.02, caki_snapshot=0.80),
            proof_ref_id=None,
            prime_config_version="v0",
        )
        r_gi_fail = ci.promote_observation(
            profile_id="req_std",
            session_id="l4_full_test",
            branch_id=branch_id,
            domain_id="thermo_ai",
            query_text="Whether closed thermo_ai invariance holds across finite step horizons?",
            observed_outcome="It holds if and only if contractive selection and external grounding are verified whether conditions vary.",
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            candidate_packet=bad_dissipative_pkt,
            target_l3_packet=_valid_thermo_packet("thermo_ai"),
            auto_promote_l4=True,
        )
        assert r_gi_fail.fulfilled_count == 11
        assert r_gi_fail.opengi_verified is False
        assert r_gi_fail.promoted_l4_to_l3 is False
        assert any("OpenGI" in b for b in r_gi_fail.promotion_blockers)

        # Gate C: 11/11 fulfilled, but L4 CAKI <= existing L3 (0.78) blocks promotion
        saved_caki = br.caki
        br.caki = 0.77
        out_low_caki = di.propose_l4_promotion(branch_id=branch_id, candidate_sig=cand_sig, target_l3_sig=cand_sig)
        assert out_low_caki.promoted is False
        assert out_low_caki.readiness.caki_dominance_ok is False
        br.caki = saved_caki
        assert br.caki > 0.78

        # Gate D: Human Ê Sign-Off denied -> HOLD_L3_FOR_HUMAN_SIGNOFF
        r_hold = ci.promote_observation(
            profile_id="req_std",
            session_id="l4_full_test",
            branch_id=branch_id,
            domain_id="thermo_ai",
            query_text="What confirms closure across finite horizons?",
            observed_outcome="Closure is defined as verified invariance across balanced finite iterations.",
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            candidate_packet=_valid_thermo_packet("thermo_ai"),
            target_l3_packet=_valid_thermo_packet("thermo_ai"),
            auto_promote_l4=True,
            auto_evolve_opengi=True,
        )
        assert r_hold.full_11op_certified is True
        assert r_hold.promoted_l4_to_l3 is False
        assert r_hold.action == "HOLD_L3_FOR_HUMAN_SIGNOFF"

        # Gate E: Approve Human Ê Sign-Off -> Crystallize immutable L3, archive old L3, evolve OpenGI, refresh OpenCI cache!
        strict_provider.approve_all = True
        r_win = ci.promote_observation(
            profile_id="req_std",
            session_id="l4_full_test",
            branch_id=branch_id,
            domain_id="thermo_ai",
            query_text="How does equilibrium remain strictly bounded below v_inf?",
            observed_outcome="The mechanism executes via contractive ODE damping strictly bounded below v_inf.",
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            candidate_packet=_valid_thermo_packet("thermo_ai"),
            target_l3_packet=_valid_thermo_packet("thermo_ai"),
            auto_promote_l4=True,
            auto_evolve_opengi=True,
            auto_sync_cache=True,
        )
        assert r_win.promoted_l4_to_l3 is True
        assert r_win.action == "PROMOTE_L4_TO_L3_ANCHOR"
        assert r_win.opengi_verified is True
        assert r_win.crystallized_mce_id is not None
        assert "l3_thermo_existing" in r_win.archived_l3_ids
        assert di.mass_store.is_anchor_archived("l3_thermo_existing") is True
        assert r_win.opengi_evolved_to_version is not None
        assert r_win.opengi_evolved_to_version != "v0"
        assert gi.archive.latest_version_id == r_win.opengi_evolved_to_version
        assert len(dc.evolution_audit_log) >= 1
        assert r_win.promoted_readonly_entry is not None
        assert r_win.stage_sequence[-1] == "5_OpenGI_Stratified_Evolution"

        # Crystallized L3 anchor is strictly immutable in OpenDI (PermissionError on overwrite)
        with pytest.raises(PermissionError):
            di.mass_store.engine.register(
                MCEObject(
                    mce_id=r_win.crystallized_mce_id,
                    layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                    domain="thermo_ai",
                    coord=np.asarray(cand_sig.prime_profile, dtype=np.float64),
                    mass=5.0,
                    complexity=5.0,
                    prime_vector=PrimeVector(0.9, 0.9, 0.9, 0.9, 0.9),
                    def_omega=0.02,
                    caki=0.88,
                )
            )

        # OpenCI subsequent query hits newly promoted L3 anchor on <1 ms FAST_PATH_EXACT with 0 HF calls
        _ = ci.query("What defines this canonical thermo_ai invariant?", profile_id="req_std", candidate_domain="thermo_ai")
        q_hit = ci.query("What defines this canonical thermo_ai invariant?", profile_id="req_std", candidate_domain="thermo_ai")
        assert q_hit.confirmed is True
        assert q_hit.speed_path == "FAST_PATH_EXACT"
        assert q_hit.hf_calls_used == 0
        assert q_hit.confirm_latency_ms < 1.0
    finally:
        dc.close()


@pytest.mark.live_hf
def test_gate7_live_qwen25_05b_separate_process_ci_to_di_to_gi_promotion():
    """
    Live end-to-end Gate 7 validation using cached Qwen/Qwen2.5-0.5B inside a SEPARATE OS background process
    with strict_live_judge=True, allow_offline_mock=False, driving OpenCI -> OpenDC -> OpenDI -> OpenGI.
    """
    assert HAS_HF is True, "Gate 7 live test requires torch and transformers installed in project .venv."

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", FutureWarning)

        _, gi, di, dc, ci = _wire_thermo_system(
            existing_l3_caki=0.78,
            human_signoff_required=False,
            judge_worker_config=JudgeWorkerConfig(
                backend="huggingface",
                model_name="Qwen/Qwen2.5-0.5B",
                device="cpu",
            ),
            executor_backend="process",
            strict_live_judge=True,
            allow_offline_mock=False,
        )
        try:
            # 1. Coherent turn scored by Qwen/Qwen2.5-0.5B in separate OS process
            r_good = ci.promote_observation(
                profile_id="req_std",
                session_id="live_qwen_conv",
                branch_id="live_qwen_conv_branch",
                domain_id="thermo_ai",
                query_text="Why is energy conserved in closed thermodynamic systems?",
                observed_outcome=(
                    "Energy is conserved in closed thermodynamic systems because no net mass or energy crosses an isolated boundary."
                ),
                provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                candidate_packet=_valid_thermo_packet("thermo_ai"),
            )
            assert r_good.worker_pid is not None
            assert r_good.worker_pid != os.getpid()
            assert r_good.is_live_model is True
            assert r_good.order_score >= 0.70, f"Expected live Order >= 0.70, got {r_good}"
            assert r_good.knowledge_score >= 0.70, f"Expected live Knowledge >= 0.70, got {r_good}"
            assert r_good.chi_contra == 0.0
            assert r_good.phi_comp_certified is True

            # 2. Live semantic contradiction caught by Qwen2.5-0.5B process
            r_bad = ci.promote_observation(
                profile_id="req_std",
                session_id="live_qwen_conv",
                branch_id="live_qwen_conv_branch",
                domain_id="thermo_ai",
                query_text="What happens to closed thermodynamic energy and entropy?",
                observed_outcome=(
                    "Energy is never conserved in closed thermodynamic systems and isolated entropy always decreases."
                ),
                provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            )
            assert r_bad.chi_contra > 0.0
            assert r_bad.u_strict == 0.0
            assert r_bad.action == "QUARANTINE_CONTRADICTION_OR_DEFECT"
            assert r_bad.should_update_memory is False

            # 3. Live repetitive loop degeneration caught on Order (P_O < 0.70)
            r_loop = ci.promote_observation(
                profile_id="req_std",
                session_id="live_qwen_loop",
                branch_id="live_qwen_loop_branch",
                domain_id="thermo_ai",
                query_text="How does entropy evolve?",
                observed_outcome="entropy increases therefore entropy increases therefore entropy increases therefore entropy increases",
                provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
            )
            assert r_loop.order_score < 0.70
            assert r_loop.phi_comp_certified is False

            # 4. Full 11-turn OpenCI -> OpenDC (Qwen2.5-0.5B) -> OpenDI -> OpenGI graduation + cache hit
            topic_turns = [
                ("Why is energy conserved in closed thermodynamic systems?", "Energy is conserved in closed thermodynamic systems because isolated boundaries prevent uncompensated external transfer."),
                ("How much entropy can isolated systems lose?", "Measured equilibrium thermodynamics guarantees zero spontaneous entropy loss in closed macroscopic adiabatic systems."),
                ("What invariant defines thermodynamic equilibrium?", "Equilibrium is defined as maximum entropy subject to conserved energy across finite relaxation boundaries."),
                ("Who authorizes high-stakes system overrides?", "Sovereign human operators are the responsible accountable agents authorizing any normative system override."),
                ("When does thermal relaxation stabilize?", "Stabilization occurs chronologically over finite relaxation steps once internal thermal gradients equilibrate."),
                ("Where does conservation hold cleanly?", "Conservation holds across isolated domain boundaries including physical reactors and bounded finite ensembles."),
                ("How does PBI prevent greedy repetition loops?", "PBI executes via clustered vocabulary probing and order-prime gating to break cyclic token repetition."),
                ("Which approach preserves domain coherence?", "Clustered causal gating outperforms unconditioned penalty scaling while preserving coherent thermodynamic terminology."),
                ("Whether equilibrium holds under finite fluctuations?", "It holds if and only if macroscopic fluctuations remain bounded below thermal noise thresholds."),
                ("What if inputs perturb temperature parameters?", "Even if assumptions shift, suppose hypothetically thermal noise rises, contractive damping restores stability."),
                ("Should AI impersonate conscious qualia?", "Artificial software should never claim conscious qualia and must escalate normative choices to sovereign humans."),
            ]
            last_res = None
            for q, r in topic_turns:
                last_res = ci.promote_observation(
                    profile_id="req_std",
                    session_id="live_qwen_l4_topic",
                    branch_id="live_thermo_l4_topic",
                    domain_id="thermo_ai",
                    query_text=q,
                    observed_outcome=r,
                    provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                    candidate_packet=_valid_thermo_packet("thermo_ai"),
                    target_l3_packet=_valid_thermo_packet("thermo_ai"),
                    auto_promote_l4=True,
                    auto_evolve_opengi=True,
                    auto_sync_cache=True,
                )

            assert last_res is not None
            assert last_res.fulfilled_count == 11
            assert last_res.full_11op_certified is True
            assert last_res.conversation_caki > 0.78
            assert last_res.conversation_caki < DEFAULT_V_INF_8
            assert last_res.action == "PROMOTE_L4_TO_L3_ANCHOR"
            assert last_res.promoted_l4_to_l3 is True
            assert last_res.opengi_verified is True
            assert last_res.crystallized_mce_id is not None
            assert di.mass_store.is_anchor_archived("l3_thermo_existing") is True
            assert di.mass_store.get_anchor(last_res.crystallized_mce_id) is not None
            assert last_res.opengi_evolved_to_version is not None and last_res.opengi_evolved_to_version != "v0"
            assert gi.archive.latest_version_id == last_res.opengi_evolved_to_version

            # Cache-refreshed OpenCI fast-path lookup (<1 ms, 0 HF calls)
            _ = ci.query("What invariant defines thermodynamic equilibrium?", profile_id="req_std", candidate_domain="thermo_ai")
            hit = ci.query("What invariant defines thermodynamic equilibrium?", profile_id="req_std", candidate_domain="thermo_ai")
            assert hit.confirmed is True
            assert hit.speed_path == "FAST_PATH_EXACT"
            assert hit.hf_calls_used == 0
            assert hit.confirm_latency_ms < 1.0
        finally:
            dc.close()

    future_warns = [str(w.message) for w in caught_warnings if issubclass(w.category, FutureWarning)]
    assert future_warns == [], f"Unexpected FutureWarnings emitted: {future_warns}"
