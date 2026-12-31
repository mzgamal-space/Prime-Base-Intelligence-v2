"""
engine.py — OpenDIEngine (Tiers 2-3 11-Question Synthesis, Two-Speed Confirm & MCE Mass)
========================================================================================
Owns MCE Mass (m) across immutable L2-L3 anchors and mutable L4 synthesis branches:
  - Sub-millisecond read-only two-speed hit confirmation for OpenCI (<1 ms FAST_PATH_EXACT)
  - 11-Question epistemic synthesis using OpenGI tools, L2-L3 Mass, VerifiedKnowledgeOracle,
    and OpenDC's Dual-Layer HF Mask (never loading raw HF weights directly)
  - OO-LLM-NN SuperPositionMCETrainer for O(K) new-knowledge composition over MCE clusters
  - Stratified epoch-(t-1) snapshot exporter for OpenGI & 11/11 + Reg L4 -> L3 promotion
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from opendi.mass_store import MCEMassStore
from opendi.synthesis_branches import L4SynthesisBranch, L4SynthesisLedger
from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.consilience_standard import PromotionReadiness
from pbi_kernel.curry_howard import (
    BoundaryRegularizer,
    ConservationClass,
    DomainTypeSignature,
    ProofTerm,
    StructuralConstraint,
    TransportResult,
    TransportStatus,
)
from pbi_kernel.fdsa import DEFAULT_REFERENCE_LIBRARY, ReferenceDomain
from pbi_kernel.knowledge_oracle import (
    EnoughThinkingOracleController,
    InMemoryVerifiedKnowledgeOracle,
    VerifiedKnowledgeOracle,
)
from pbi_kernel.mce import KnowledgeLayer, MCEObject
from pbi_kernel.neural import MCECompositionResult, SuperPositionMCETrainer
from pbi_kernel.primes import PrimeVector
from pbi_kernel.role_metrics import LivingOrderResult, compute_living_order
from pbi_kernel.tier_router import ExecutionTier, TierRouter
from prime_bus.errors import BusRouteNotFoundError, BusValidationError
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    CuratedTurnPush,
    EscalationSynthRequest,
    EscalationSynthResponse,
    HFMaskRequest,
    HumanSignOffCertificate,
    HumanSignOffRequest,
    L3SnapshotItem,
    L3SnapshotRequest,
    L3SnapshotResponse,
    L4FrictionEvent,
    MaskedInferenceResult,
    MCEGatewayMetrics,
    MessageKind,
    MissingInfoQuery,
    PeriodicGrammarConstraint,
    PrimeAnalogyPacket,
    PrimeConfigEvolutionDelta,
    ProvenanceTag,
    TwoSpeedConfirmRequest,
    TwoSpeedConfirmResponse,
)
from prime_bus.transport import PrimeBusTransport

_DEFAULT_ANCHOR_SCHEMAS: Dict[str, Tuple[ConservationClass, Tuple[str, ...], KnowledgeLayer, float, str]] = {
    "Resistor_Equilibrium": (
        ConservationClass.CONSERVATIVE_FLUX,
        ("kirchhoff_current_law", "linear_equilibrium", "acyclic_constraint_graph", "energy_minimizing"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.82,
        "Verified L2 Resistor Equilibrium & Kirchhoff current-law anchor.",
    ),
    "Scientific_Fact_Verification": (
        ConservationClass.DEDUCTIVE_LOGICAL,
        ("non_contradiction_invariant", "empirical_grounding", "falsifiable_claim"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.84,
        "Verified L3 Scientific Fact Verification & empirical grounding anchor.",
    ),
    "Knowledge_Retrieval_Anchor": (
        ConservationClass.EPISTEMIC_RETRIEVAL,
        ("immutable_source_provenance", "entropy_compression", "retrieval_consistency"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.81,
        "Verified L3 Knowledge Retrieval provenance anchor.",
    ),
    "Balanced_Causal_Attractor": (
        ConservationClass.CAUSAL_BALANCED,
        ("causal_directionality", "time_step_positivity", "tripartite_balance"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.80,
        "Verified L3 Balanced Causal Attractor anchor.",
    ),
}


@dataclass(frozen=True)
class SynthesisResult:
    topic_id: str
    query: str
    answer_text: str
    abstained: bool
    abstention_reason: str
    resolved_tier: str
    underlying_tier: str
    packet: Optional[PrimeAnalogyPacket]
    masked_hf_result: Optional[MaskedInferenceResult]
    missing_info_query: Optional[MissingInfoQuery]
    caki_after: float
    fulfilled_count: int
    signoff_cert_id: Optional[str] = None


@dataclass(frozen=True)
class L4PromotionOutcome:
    promoted: bool
    branch_id: str
    crystallized_mce_id: Optional[str]
    new_l3_epoch: int
    readiness: PromotionReadiness
    reg_transport: Optional[TransportResult]
    signoff_request: Optional[HumanSignOffRequest]
    signoff_certificate: Optional[HumanSignOffCertificate]
    blockers: Tuple[str, ...] = ()
    archived_l3_ids: Tuple[str, ...] = ()
    opengi_verified: bool = True
    opengi_packet: Optional[PrimeAnalogyPacket] = None
    crystallized_item: Optional[L3SnapshotItem] = None
    crystallized_packet: Optional[PrimeAnalogyPacket] = None


class OpenDIEngine:
    """
    Tiers 2-3 Epistemic Synthesis, Two-Speed Confirmation & MCE Knowledge Mass Engine (`BusEndpoint.OPENDI`).
    """

    def __init__(
        self,
        oracle: Optional[VerifiedKnowledgeOracle] = None,
        auto_bootstrap: bool = True,
        super_cluster_dim: int = 32,
        l3_caki_floor: float = 0.75,
    ) -> None:
        self.mass_store = MCEMassStore()
        self.branches = L4SynthesisLedger(l3_caki_floor=l3_caki_floor)
        self.tier_router = TierRouter()
        self.regularizer = BoundaryRegularizer()
        self.oracle: VerifiedKnowledgeOracle = oracle or InMemoryVerifiedKnowledgeOracle()
        self.oracle_controller = EnoughThinkingOracleController(oracle=self.oracle)
        self.super_cluster_dim = int(super_cluster_dim)
        self.mce_trainer: Optional[SuperPositionMCETrainer] = None
        self.received_evolutions: List[PrimeConfigEvolutionDelta] = []
        self.last_living_order: Optional[LivingOrderResult] = None
        self._epoch_living_order: Dict[int, LivingOrderResult] = {}
        self._bus: Optional[PrimeBusTransport] = None

        if auto_bootstrap:
            self.bootstrap_default_mass()

    def bootstrap_default_mass(self) -> int:
        """Seed immutable L2-L3 Knowledge Mass anchors at epoch 0 from DEFAULT_REFERENCE_LIBRARY."""
        ref_by_name = {d.name: d for d in DEFAULT_REFERENCE_LIBRARY}
        seeded = 0
        for dom_name, (cons_cls, preds, layer, caki_val, desc) in _DEFAULT_ANCHOR_SCHEMAS.items():
            mce_id = f"l3_{dom_name}" if layer == KnowledgeLayer.L3_CROSS_DOMAIN else f"l2_{dom_name}"
            if self.mass_store.get_anchor(mce_id) is not None:
                continue
            dom = ref_by_name[dom_name]
            pv = PrimeVector.from_array(np.clip(np.asarray(dom.profile, dtype=np.float64) * 1.6, 0.25, 0.96))
            obj = MCEObject(
                mce_id=mce_id,
                layer=layer,
                domain=dom_name,
                coord=np.asarray(dom.profile, dtype=np.float64),
                mass=float(len(preds) + 2),
                complexity=float(len(preds)),
                prime_vector=pv,
                def_omega=0.02,
                caki=min(caki_val, DEFAULT_V_INF_8 - 0.01),
                verified_external=True,
                content=desc,
                epoch_id=0,
            )
            w_diag = tuple(float(x) for x in np.diag(dom.balance_tensor_W_D))
            pkt = PrimeAnalogyPacket(
                packet_id=f"pkt_{mce_id}",
                kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
                source=BusEndpoint.OPENCI,
                target=BusEndpoint.OPENDI,
                epoch_id=0,
                universe_level=0,
                domain_id=dom_name,
                prime_profile=dom.profile,
                conservation_class=cons_cls,
                constraints_present=tuple(sorted(preds)),
                reg_residuals=(),
                step_budget=64,
                min_delta_t=1e-6,
                W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
                W_D_full=None,
                k_D=dom.k_D,
                D_H=float(np.log(1000.0) / np.log(1.0 / dom.k_D)),
                epsilon=0.0,
                transport_status=TransportStatus.EXACT_TRANSPORT,
                mce_gateway=MCEGatewayMetrics(
                    mass_m=obj.mass,
                    complexity_c=obj.complexity,
                    entropy_def_omega=obj.def_omega,
                    caki_snapshot=obj.caki,
                ),
                proof_ref_id=f"proof_{dom_name}",
                prime_config_version="v0",
            )
            self.mass_store.register_anchor(obj, packet=pkt)
            seeded += 1

        clusters = self.mass_store.build_frozen_super_clusters(dim=self.super_cluster_dim)
        if clusters:
            self.mce_trainer = SuperPositionMCETrainer(clusters=clusters, lr=0.40)
        return seeded

    def _sync_mce_trainer(self) -> None:
        anchors = self.mass_store.all_anchors()
        if not anchors:
            return
        if self.mce_trainer is None:
            clusters = self.mass_store.build_frozen_super_clusters(dim=self.super_cluster_dim)
            if clusters:
                self.mce_trainer = SuperPositionMCETrainer(clusters=clusters, lr=0.40)
            return
        existing = {cl.name for cl in self.mce_trainer.clusters}
        for obj in anchors:
            if obj.mce_id not in existing:
                new_cl = self.mass_store.build_super_cluster_for_object(obj, dim=self.super_cluster_dim)
                self.mce_trainer.add_new_mce_cluster(new_cl)
                existing.add(obj.mce_id)

    def train_mce_super_cluster_for_new_knowledge(
        self,
        task_id: str,
        x: np.ndarray,
        y_target: np.ndarray,
        max_steps: int = 80,
        tol_mse: float = 1e-6,
    ) -> MCECompositionResult:
        """
        Train O(K) SuperPosition weights over crystallized MCE Super Clusters for new knowledge
        without modifying frozen HF weights or overwriting L0-L3 anchors (Comment 2).
        """
        self._sync_mce_trainer()
        if self.mce_trainer is None:
            raise RuntimeError("No crystallized L2-L3 anchors available for SuperPositionMCETrainer.")
        return self.mce_trainer.train_for_new_knowledge(
            task_id=task_id,
            x=x,
            y_target=y_target,
            max_steps=max_steps,
            tol_mse=tol_mse,
        )

    def confirm_hit(self, req: TwoSpeedConfirmRequest) -> TwoSpeedConfirmResponse:
        """Two-speed read-only confirmation for OpenCI (<1 ms exact path vs deep escalation)."""
        t0 = time.perf_counter()
        routing = self.tier_router.route(
            req.query_text,
            required_operators=req.active_operators if req.active_operators else None,
        )
        underlying = routing.underlying_strictness_tier
        tier_str = underlying.value

        if underlying == ExecutionTier.TIER3_BOUNDARY_ONLY or routing.requires_human_signoff:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return TwoSpeedConfirmResponse(
                request_id=req.request_id,
                confirmed=False,
                speed_path="ABSTAINED_REQUIRES_OPENDC",
                confirm_latency_ms=elapsed_ms,
                resolved_tier="TIER3_BOUNDARY_ONLY",
                caki_verified=0.0,
                reg_residuals=req.analogy_packet.reg_residuals,
                escalation_reason="Tier-3 Who/Should boundary requires OpenDC Human Ê Sign-Off governance.",
            )

        stored = self.mass_store.get_anchor(req.candidate_mce_id)
        stored_hash = self.mass_store.get_schema_hash(req.candidate_mce_id)
        pkt = req.analogy_packet

        is_exact = (
            stored is not None
            and req.candidate_layer <= int(KnowledgeLayer.L3_CROSS_DOMAIN)
            and int(stored.epoch_id) == int(req.candidate_epoch_id)
            and int(req.candidate_epoch_id) <= self.mass_store.current_l3_epoch
            and req.candidate_schema_hash == stored_hash
            and pkt.schema_hash == stored_hash
            and pkt.epsilon == 0.0
            and len(pkt.reg_residuals) == 0
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if is_exact and stored is not None:
            return TwoSpeedConfirmResponse(
                request_id=req.request_id,
                confirmed=True,
                speed_path="FAST_PATH_EXACT",
                confirm_latency_ms=elapsed_ms,
                resolved_tier=tier_str,  # type: ignore[arg-type]
                caki_verified=float(stored.caki),
                reg_residuals=(),
                escalation_reason="",
            )

        reasons: List[str] = []
        if stored is None:
            reasons.append(f"Unknown anchor '{req.candidate_mce_id}'")
        elif req.candidate_schema_hash != stored_hash or int(stored.epoch_id) != int(req.candidate_epoch_id):
            reasons.append("Epoch or schema_hash mismatch with immutable L2-L3 anchor")
        if pkt.epsilon > 0.0 or pkt.reg_residuals:
            reasons.append(f"Non-zero graded gap (eps={pkt.epsilon:.4f}, residuals={len(pkt.reg_residuals)})")
        return TwoSpeedConfirmResponse(
            request_id=req.request_id,
            confirmed=False,
            speed_path="DEEP_ESCALATED",
            confirm_latency_ms=elapsed_ms,
            resolved_tier=tier_str,  # type: ignore[arg-type]
            caki_verified=float(stored.caki if stored is not None else 0.0),
            reg_residuals=pkt.reg_residuals,
            escalation_reason="; ".join(reasons) or "Escalated to OpenDC + OpenGI deep synthesis.",
        )

    def answer_and_synthesize(
        self,
        query: str,
        active_operators: Tuple[str, ...] = (),
        topic_id: str = "default",
        target_sig: Optional[DomainTypeSignature] = None,
        required_predicates: Sequence[str] = (),
        prompt_text: Optional[str] = None,
        model_profile: str = "default",
        max_new_tokens: int = 16,
        safety_c_inf_threshold: float = 0.65,
        use_hf_mask: bool = True,
        external_grounded: bool = True,
        incoming_packet: Optional[PrimeAnalogyPacket] = None,
        grammar_allowed_tokens: Optional[Tuple[int, ...]] = None,
        periodic_grammar: Optional[PeriodicGrammarConstraint] = None,
        grammar_max_steps: Optional[int] = None,
        semantic_target_tokens: Optional[Tuple[int, ...]] = None,
    ) -> SynthesisResult:
        """
        Synthesize 11-Q epistemic answer using OpenGI deduction, internal L2-L3 Mass,
        VerifiedKnowledgeOracle stopping/missing-info, and OpenDC Dual-Layer HF Mask.
        """
        routing = self.tier_router.route(
            query,
            required_operators=active_operators if active_operators else None,
        )
        ops_tuple = routing.matched_operators
        domain_id = target_sig.domain_id if target_sig is not None else (
            incoming_packet.domain_id if incoming_packet is not None else "Scientific_Fact_Verification"
        )
        branch = self.branches.get_or_create_branch(branch_id=topic_id, domain=domain_id)

        # 1. VerifiedKnowledgeOracle corroboration check (Comment 1)
        if required_predicates:
            self.oracle_controller.reset()
            _ = self.oracle_controller.evaluate_step(
                step_idx=1, domain_id=domain_id, required_predicates=required_predicates, I_nc=200.0
            )
            verdict = self.oracle_controller.evaluate_step(
                step_idx=2, domain_id=domain_id, required_predicates=required_predicates, I_nc=420.0
            )
            if verdict.action == "HALT_MISSING_INFO" and verdict.missing_info is not None:
                miq = MissingInfoQuery(
                    query_id=f"miq_di_{uuid.uuid4().hex[:10]}",
                    requester=BusEndpoint.OPENDI,
                    domain_id=domain_id,
                    missing_predicates=verdict.missing_info.missing_predicates,
                    missing_operators=verdict.missing_info.missing_operators,
                    recommended_sources=verdict.missing_info.recommended_sources,
                    reason=verdict.missing_info.reason,
                )
                return SynthesisResult(
                    topic_id=topic_id,
                    query=query,
                    answer_text="",
                    abstained=True,
                    abstention_reason=miq.reason,
                    resolved_tier=routing.tier.value,
                    underlying_tier=routing.underlying_strictness_tier.value,
                    packet=None,
                    masked_hf_result=None,
                    missing_info_query=miq,
                    caki_after=branch.caki,
                    fulfilled_count=len(branch.session.fulfilled_operators()),
                )

        # 2. Construct / refine PrimeAnalogyPacket via OpenGI over prime_bus when attached
        pkt: Optional[PrimeAnalogyPacket] = incoming_packet
        if pkt is None:
            pkt = self.mass_store.get_packet(f"l3_{domain_id}") or self.mass_store.get_packet(f"l2_{domain_id}")
        if pkt is None:
            sig = target_sig or DomainTypeSignature(
                domain_id=domain_id,
                prime_profile=routing.blended_w5,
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
            w_diag = tuple(float(5.0 * max(x, 1e-4)) for x in sig.prime_profile)
            pkt = PrimeAnalogyPacket(
                packet_id=f"pkt_di_{uuid.uuid4().hex[:10]}",
                kind=MessageKind.ANALOGY_TRANSPORT_REQ,
                source=BusEndpoint.OPENDI,
                target=BusEndpoint.OPENGI,
                epoch_id=self.mass_store.current_l3_epoch,
                universe_level=sig.universe_level,
                domain_id=sig.domain_id,
                prime_profile=sig.prime_profile,
                conservation_class=sig.conservation_class,
                constraints_present=tuple(sorted(str(c) for c in sig.constraints)),
                reg_residuals=(),
                step_budget=sig.step_budget,
                min_delta_t=sig.min_delta_t,
                W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
                W_D_full=None,
                k_D=0.35,
                D_H=1.45,
                epsilon=0.0,
                transport_status=TransportStatus.EXACT_TRANSPORT,
                mce_gateway=MCEGatewayMetrics(
                    mass_m=8.0,
                    complexity_c=3.0,
                    entropy_def_omega=branch.def_omega,
                    caki_snapshot=branch.caki,
                ),
                proof_ref_id=None,
                prime_config_version="v0",
            )

        if self._bus is not None:
            gi_req_pkt = PrimeAnalogyPacket(
                packet_id=f"pkt_gi_req_{uuid.uuid4().hex[:8]}",
                kind=MessageKind.ANALOGY_TRANSPORT_REQ,
                source=BusEndpoint.OPENDI,
                target=BusEndpoint.OPENGI,
                epoch_id=pkt.epoch_id,
                universe_level=pkt.universe_level,
                domain_id=pkt.domain_id,
                prime_profile=pkt.prime_profile,
                conservation_class=pkt.conservation_class,
                constraints_present=pkt.constraints_present,
                reg_residuals=pkt.reg_residuals,
                step_budget=pkt.step_budget,
                min_delta_t=pkt.min_delta_t,
                W_D_diag=pkt.W_D_diag,
                W_D_full=pkt.W_D_full,
                k_D=pkt.k_D,
                D_H=pkt.D_H,
                epsilon=pkt.epsilon,
                transport_status=pkt.transport_status,
                mce_gateway=pkt.mce_gateway,
                proof_ref_id=pkt.proof_ref_id,
                prime_config_version=pkt.prime_config_version,
            )
            try:
                resp_pkt = self._bus.send(
                    BusEnvelope(
                        source=BusEndpoint.OPENDI,
                        target=BusEndpoint.OPENGI,
                        kind=MessageKind.ANALOGY_TRANSPORT_REQ,
                        payload=gi_req_pkt,
                    )
                )
                if isinstance(resp_pkt, PrimeAnalogyPacket):
                    admissible_gi = resp_pkt.transport_status in (
                        TransportStatus.EXACT_TRANSPORT,
                        TransportStatus.GRADED_TRANSPORT,
                        TransportStatus.BOUNDARY_ONLY_PASS,
                    )
                    structural_gi_reject = resp_pkt.transport_status in (
                        TransportStatus.REJECTED_CONTRADICTION_BOTTOM,
                        TransportStatus.REJECTED_UNSTRATIFIED_ORDER,
                        TransportStatus.REJECTED_RESOURCE_BUDGET,
                        TransportStatus.REJECTED_SCALAR_COLLISION,
                    )
                    if admissible_gi or structural_gi_reject:
                        pkt = resp_pkt
            except BusRouteNotFoundError:
                pass

        # 3. Execute masked Hugging Face synthesis exclusively via OpenDC HF_MASK_REQ
        masked_res: Optional[MaskedInferenceResult] = None
        if use_hf_mask and self._bus is not None:
            hf_req = HFMaskRequest(
                request_id=f"hf_{uuid.uuid4().hex[:10]}",
                model_profile=model_profile,
                prompt_redacted=prompt_text or query,
                query_text=query,
                active_operators=ops_tuple,
                target_packet=PrimeAnalogyPacket(
                    packet_id=f"pkt_dc_{uuid.uuid4().hex[:8]}",
                    kind=MessageKind.HF_MASK_REQ,
                    source=BusEndpoint.OPENDI,
                    target=BusEndpoint.OPENDC,
                    epoch_id=pkt.epoch_id,
                    universe_level=pkt.universe_level,
                    domain_id=pkt.domain_id,
                    prime_profile=pkt.prime_profile,
                    conservation_class=pkt.conservation_class,
                    constraints_present=pkt.constraints_present,
                    reg_residuals=pkt.reg_residuals,
                    step_budget=pkt.step_budget,
                    min_delta_t=pkt.min_delta_t,
                    W_D_diag=pkt.W_D_diag,
                    W_D_full=pkt.W_D_full,
                    k_D=pkt.k_D,
                    D_H=pkt.D_H,
                    epsilon=pkt.epsilon,
                    transport_status=pkt.transport_status,
                    mce_gateway=pkt.mce_gateway,
                    proof_ref_id=pkt.proof_ref_id,
                    prime_config_version=pkt.prime_config_version,
                ),
                max_new_tokens=max_new_tokens,
                grammar_allowed_tokens=grammar_allowed_tokens,
                semantic_target_tokens=semantic_target_tokens,
                safety_c_inf_threshold=safety_c_inf_threshold,
                periodic_grammar=periodic_grammar,
                grammar_max_steps=grammar_max_steps,
            )
            try:
                out_hf = self._bus.send(
                    BusEnvelope(
                        source=BusEndpoint.OPENDI,
                        target=BusEndpoint.OPENDC,
                        kind=MessageKind.HF_MASK_REQ,
                        payload=hf_req,
                    )
                )
                if isinstance(out_hf, MaskedInferenceResult):
                    masked_res = out_hf
                    if masked_res.abstained:
                        return SynthesisResult(
                            topic_id=topic_id,
                            query=query,
                            answer_text="",
                            abstained=True,
                            abstention_reason=masked_res.abstention_reason,
                            resolved_tier=routing.tier.value,
                            underlying_tier=routing.underlying_strictness_tier.value,
                            packet=pkt,
                            masked_hf_result=masked_res,
                            missing_info_query=None,
                            caki_after=branch.caki,
                            fulfilled_count=len(branch.session.fulfilled_operators()),
                            signoff_cert_id=masked_res.human_signoff_cert_id,
                        )
            except BusRouteNotFoundError:
                masked_res = None

        hits = self.mass_store.search_read_only(
            query_coord=np.asarray(pkt.prime_profile, dtype=np.float64),
            query_w5=np.asarray(routing.blended_w5, dtype=np.float64),
            top_k=1,
        )
        anchor_summary = hits[0].mce.content if hits else f"Synthesized answer for {domain_id}"
        answer_text = (
            f"{masked_res.diept_marker} {masked_res.generated_text}".strip()
            if (masked_res is not None and masked_res.generated_text.strip())
            else f"[OpenDI {routing.underlying_strictness_tier.value}] {anchor_summary}"
        )

        self.branches.record_turn(
            branch_id=topic_id,
            query=query,
            response_text=answer_text,
            query_operators=ops_tuple,
            answer_operator=ops_tuple[0] if ops_tuple else "What",
            order_score=0.95,
            knowledge_score=0.94,
            chi_contra=0.0,
            external_grounded=external_grounded,
            domain=domain_id,
            rationale="Verified OpenDI synthesis turn.",
        )
        ev = branch.session.evaluate(scope="full_11_operators")
        lo_res = compute_living_order(
            caki=branch.caki,
            knowledge_score=0.94,
            order_score=0.95,
            def_omega=branch.def_omega,
            chi_contra=0.0,
            epsilon=pkt.epsilon,
            steps_used=1,
            step_budget=pkt.step_budget,
            mass_m=float(pkt.mce_gateway.mass_m),
            epoch_id=self.mass_store.current_l3_epoch,
            domain_id=domain_id,
        )
        self.last_living_order = lo_res
        self._epoch_living_order[lo_res.epoch_id] = lo_res
        return SynthesisResult(
            topic_id=topic_id,
            query=query,
            answer_text=answer_text,
            abstained=False,
            abstention_reason="",
            resolved_tier=routing.tier.value,
            underlying_tier=routing.underlying_strictness_tier.value,
            packet=pkt,
            masked_hf_result=masked_res,
            missing_info_query=None,
            caki_after=branch.caki,
            fulfilled_count=ev.fulfilled_count,
            signoff_cert_id=(masked_res.human_signoff_cert_id if masked_res else None),
        )

    def ingest_curated_exogenous_update(
        self,
        push_cert_id: str,
        curated_event: L4FrictionEvent,
        branch_id: Optional[str] = None,
        record_as_turn: bool = False,
    ) -> L4SynthesisBranch:
        """Admit ONLY OpenDC-filtered exogenous updates into L4 synthesis branches."""
        if not str(push_cert_id).strip():
            raise BusValidationError("push_cert_id must be non-empty.")
        target_branch = branch_id or f"l4_{curated_event.session_id}"
        return self.branches.ingest_curated_event(
            branch_id=target_branch,
            event=curated_event,
            domain=curated_event.requirement_profile_id,
            record_as_turn=record_as_turn,
        )

    def export_immutable_l3_snapshot(self, up_to_epoch: Optional[int] = None) -> L3SnapshotResponse:
        return self.mass_store.export_immutable_l3_snapshot(up_to_epoch=up_to_epoch)

    def _verify_candidate_with_opengi(
        self,
        candidate_sig: DomainTypeSignature,
        eff_bus: Optional[PrimeBusTransport],
    ) -> Tuple[bool, Optional[PrimeAnalogyPacket], Optional[str]]:
        if eff_bus is None:
            return True, None, None
        w_diag = tuple(float(5.0 * max(v, 1e-4)) for v in candidate_sig.prime_profile)
        probe_pkt = PrimeAnalogyPacket(
            packet_id=f"pkt_gi_verify_{uuid.uuid4().hex[:8]}",
            kind=MessageKind.ANALOGY_TRANSPORT_REQ,
            source=BusEndpoint.OPENDI,
            target=BusEndpoint.OPENGI,
            epoch_id=self.mass_store.current_l3_epoch,
            universe_level=candidate_sig.universe_level,
            domain_id=candidate_sig.domain_id,
            prime_profile=candidate_sig.prime_profile,
            conservation_class=candidate_sig.conservation_class,
            constraints_present=tuple(sorted(str(c) for c in candidate_sig.constraints)),
            reg_residuals=(),
            step_budget=candidate_sig.step_budget,
            min_delta_t=candidate_sig.min_delta_t,
            W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
            W_D_full=None,
            k_D=0.38,
            D_H=float(np.log(1000.0) / np.log(1.0 / 0.38)),
            epsilon=0.0,
            transport_status=TransportStatus.EXACT_TRANSPORT,
            mce_gateway=MCEGatewayMetrics(
                mass_m=float(max(1, len(candidate_sig.constraints))),
                complexity_c=float(candidate_sig.universe_level + 1),
                entropy_def_omega=0.02,
                caki_snapshot=0.80,
            ),
            proof_ref_id=None,
            prime_config_version="v0",
        )
        try:
            gi_resp = eff_bus.send(
                BusEnvelope(
                    source=BusEndpoint.OPENDI,
                    target=BusEndpoint.OPENGI,
                    kind=MessageKind.ANALOGY_TRANSPORT_REQ,
                    payload=probe_pkt,
                )
            )
            if isinstance(gi_resp, PrimeAnalogyPacket):
                admissible = gi_resp.transport_status in (
                    TransportStatus.EXACT_TRANSPORT,
                    TransportStatus.GRADED_TRANSPORT,
                    TransportStatus.BOUNDARY_ONLY_PASS,
                )
                blocker = (
                    None
                    if admissible
                    else (
                        f"OpenGI Tier-1 verification rejected candidate '{candidate_sig.domain_id}' "
                        f"({gi_resp.transport_status.value}, eps={gi_resp.epsilon:.4f})."
                    )
                )
                return admissible, gi_resp, blocker
        except BusRouteNotFoundError:
            return True, None, None
        return True, None, None

    def propose_l4_promotion(
        self,
        branch_id: str,
        candidate_sig: DomainTypeSignature,
        target_l3_sig: DomainTypeSignature,
        bus: Optional[PrimeBusTransport] = None,
        l3_reference_caki: Optional[float] = None,
        human_signoff_required: Optional[bool] = None,
        human_signoff_present: Optional[bool] = None,
        verify_with_opengi: bool = True,
    ) -> L4PromotionOutcome:
        """
        Propose L4 -> L3 crystallization after enforcing:
          1. All 11/11 Q_omega operators fulfilled with Phi_comp & L4 CAKI > L3 CAKI
          2. Zero unresolved Reg residual obligations (candidate_sig -> target_l3_sig)
          3. Tier-1 OpenGI verification of candidate signature when OpenGI is attached
          4. Explicit OpenDC Human Ê Sign-Off Certificate (respecting OpenDC signoff policy)
        """
        eff_bus = bus or self._bus
        br = self.branches.get_or_create_branch(branch_id=branch_id, domain=target_l3_sig.domain_id)
        eff_l3_ref = (
            float(l3_reference_caki)
            if l3_reference_caki is not None
            else self.mass_store.get_active_l3_max_caki(target_l3_sig.domain_id)
        )

        # Pre-check 11/11 and CAKI without premature sign-off failure so blockers stay accurate
        pre_readiness = br.session.check_l4_promotion_readiness(
            l3_reference_caki=eff_l3_ref,
            l3_caki_floor=self.branches.l3_caki_floor,
            branch_caki=br.caki,
            branch_def_omega=br.def_omega,
            human_signoff_present=True,
            human_signoff_required=True,
        )

        structural_blockers: List[str] = []
        wf_ok, wf_status, wf_msgs = candidate_sig.check_well_formed()
        if not wf_ok:
            structural_blockers.append(
                f"Candidate L4 signature ill-formed ({wf_status.value if wf_status else 'INVALID'}): {'; '.join(wf_msgs)}"
            )
        tgt_ok, tgt_status, tgt_msgs = target_l3_sig.check_well_formed()
        if not tgt_ok:
            structural_blockers.append(
                f"Target L3 signature ill-formed ({tgt_status.value if tgt_status else 'INVALID'}): {'; '.join(tgt_msgs)}"
            )

        opengi_verified = True
        opengi_pkt: Optional[PrimeAnalogyPacket] = None
        if verify_with_opengi and wf_ok:
            opengi_verified, opengi_pkt, gi_blocker = self._verify_candidate_with_opengi(candidate_sig, eff_bus)
            if gi_blocker is not None:
                structural_blockers.append(gi_blocker)

        reg_transport: Optional[TransportResult] = None
        if wf_ok and tgt_ok:
            cand_dom = ReferenceDomain(
                name=candidate_sig.domain_id,
                profile=candidate_sig.prime_profile,
                k_D=0.38,
                omega_e_ref=candidate_sig.omega_e_ref,
                description="L4 promotion candidate",
            )
            cand_proof = ProofTerm(
                proof_id=f"cand_{branch_id}_{uuid.uuid4().hex[:6]}",
                signature=candidate_sig,
                reference_domain=cand_dom,
                layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                verified_caki=min(0.89, max(0.0, pre_readiness.l4_caki)),
                normalization_steps=1,
            )
            reg_transport = self.regularizer.check_and_transport(cand_proof, target_l3_sig, max_epsilon=0.05)

        if candidate_sig.conservation_class != target_l3_sig.conservation_class:
            structural_blockers.append(
                f"Conservation class mismatch: {candidate_sig.conservation_class.value} != {target_l3_sig.conservation_class.value}."
            )
        conflicts = frozenset(c for c in target_l3_sig.constraints if c.negated() in candidate_sig.constraints)
        if conflicts:
            structural_blockers.append(f"Polarity conflict in L4 -> L3 promotion: {sorted(str(c) for c in conflicts)}")
        unresolved_residuals = frozenset(target_l3_sig.constraints - candidate_sig.constraints)
        if unresolved_residuals:
            structural_blockers.append(
                f"Unresolved Reg residual obligations for L3 promotion: {sorted(str(c) for c in unresolved_residuals)}."
            )
        if reg_transport is not None and not reg_transport.admissible and not structural_blockers:
            structural_blockers.append(
                f"Reg transport failed ({reg_transport.status.value}, eps={reg_transport.epsilon:.4f})."
            )

        if (not pre_readiness.ready) or structural_blockers:
            all_b = tuple(list(pre_readiness.blockers) + structural_blockers)
            return L4PromotionOutcome(
                promoted=False,
                branch_id=branch_id,
                crystallized_mce_id=None,
                new_l3_epoch=self.mass_store.current_l3_epoch,
                readiness=pre_readiness,
                reg_transport=reg_transport,
                signoff_request=None,
                signoff_certificate=None,
                blockers=all_b,
                archived_l3_ids=(),
                opengi_verified=opengi_verified,
                opengi_packet=opengi_pkt,
            )

        digest_src = json.dumps(
            {
                "branch_id": branch_id,
                "domain": target_l3_sig.domain_id,
                "l4_caki": round(pre_readiness.l4_caki, 8),
                "constraints": sorted(str(c) for c in target_l3_sig.constraints),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(digest_src).hexdigest()
        so_req = HumanSignOffRequest(
            signoff_req_id=f"l4l3_{branch_id}_{uuid.uuid4().hex[:8]}",
            requester=BusEndpoint.OPENDI,
            reason_kind="L4_TO_L3_CRYSTALLIZATION",
            summary=f"L4 -> L3 promotion for '{branch_id}' (11/11 Q_omega, CAKI={pre_readiness.l4_caki:.4f})",
            payload_digest_sha256=digest,
            l4_caki=pre_readiness.l4_caki,
            l3_ref_caki=pre_readiness.required_l3_caki,
            reg_residuals=tuple(sorted(str(c) for c in unresolved_residuals)),
        )

        cert: Optional[HumanSignOffCertificate] = None
        if eff_bus is not None:
            out_cert = eff_bus.send(
                BusEnvelope(
                    source=BusEndpoint.OPENDI,
                    target=BusEndpoint.OPENDC,
                    kind=MessageKind.HUMAN_SIGNOFF_REQ,
                    payload=so_req,
                )
            )
            if isinstance(out_cert, HumanSignOffCertificate):
                cert = out_cert

        eff_signoff_req = True if human_signoff_required is None else bool(human_signoff_required)
        cert_approved = bool(cert is not None and cert.approved and cert.signed_payload_digest == digest)
        if human_signoff_present is False:
            signoff_present = False
            eff_signoff_req = True
        else:
            signoff_present = cert_approved or bool(human_signoff_present)
            if cert is not None and human_signoff_required is None:
                eff_signoff_req = not cert.signoff_bypassed_prototype_mode

        final_readiness = br.session.check_l4_promotion_readiness(
            l3_reference_caki=eff_l3_ref,
            l3_caki_floor=self.branches.l3_caki_floor,
            branch_caki=br.caki,
            branch_def_omega=br.def_omega,
            human_signoff_present=signoff_present,
            human_signoff_required=eff_signoff_req,
        )

        if not final_readiness.ready or (cert is not None and not cert.approved) or (human_signoff_present is False):
            extra = [cert.notes] if (cert is not None and not cert.approved and cert.notes) else []
            return L4PromotionOutcome(
                promoted=False,
                branch_id=branch_id,
                crystallized_mce_id=None,
                new_l3_epoch=self.mass_store.current_l3_epoch,
                readiness=final_readiness,
                reg_transport=reg_transport,
                signoff_request=so_req,
                signoff_certificate=cert,
                blockers=tuple(list(final_readiness.blockers) + extra),
                archived_l3_ids=(),
                opengi_verified=opengi_verified,
                opengi_packet=opengi_pkt,
            )

        next_ep = self.mass_store.current_l3_epoch + 1
        mce_id = f"l3_{branch_id}_ep{next_ep}"
        w_diag = (
            tuple(float(x) for x in np.diag(reg_transport.transported_W_D))
            if (reg_transport is not None and reg_transport.transported_W_D is not None)
            else tuple(float(5.0 * max(v, 1e-4)) for v in target_l3_sig.prime_profile)
        )
        new_pkt = PrimeAnalogyPacket(
            packet_id=f"pkt_{mce_id}",
            kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
            source=BusEndpoint.OPENCI,
            target=BusEndpoint.OPENDI,
            epoch_id=next_ep,
            universe_level=target_l3_sig.universe_level,
            domain_id=target_l3_sig.domain_id,
            prime_profile=target_l3_sig.prime_profile,
            conservation_class=target_l3_sig.conservation_class,
            constraints_present=tuple(sorted(str(c) for c in target_l3_sig.constraints)),
            reg_residuals=(),
            step_budget=target_l3_sig.step_budget,
            min_delta_t=target_l3_sig.min_delta_t,
            W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
            W_D_full=None,
            k_D=float(reg_transport.transported_k_D or 0.38) if reg_transport else 0.38,
            D_H=float(np.log(1000.0) / np.log(1.0 / 0.38)),
            epsilon=0.0,
            transport_status=TransportStatus.EXACT_TRANSPORT,
            mce_gateway=MCEGatewayMetrics(
                mass_m=11.0,
                complexity_c=11.0,
                entropy_def_omega=br.def_omega,
                caki_snapshot=pre_readiness.l4_caki,
            ),
            proof_ref_id=(
                reg_transport.source_proof.proof_id
                if (reg_transport and reg_transport.source_proof is not None)
                else None
            ),
            prime_config_version="v1",
        )
        cryst_obj = self.mass_store.crystallize_l3_anchor(
            mce_id=mce_id,
            domain=target_l3_sig.domain_id,
            coord=np.asarray(target_l3_sig.prime_profile, dtype=np.float64),
            mass=11.0,
            complexity=11.0,
            prime_vector=br.prime_vector,
            def_omega=br.def_omega,
            caki=min(pre_readiness.l4_caki, DEFAULT_V_INF_8 - 1e-7),
            content=f"Promoted L3 anchor from L4 branch '{branch_id}' (11/11 Q_omega verified).",
            packet=new_pkt,
        )
        archived_ids = self.mass_store._last_archived_ids
        br.promoted_l3_id = mce_id
        self._sync_mce_trainer()
        lo_promo = compute_living_order(
            caki=cryst_obj.caki,
            knowledge_score=1.0,
            order_score=1.0,
            def_omega=br.def_omega,
            chi_contra=0.0,
            epsilon=0.0,
            steps_used=1,
            step_budget=target_l3_sig.step_budget,
            mass_m=11.0,
            epoch_id=self.mass_store.current_l3_epoch,
            domain_id=target_l3_sig.domain_id,
        )
        self.last_living_order = lo_promo
        self._epoch_living_order[lo_promo.epoch_id] = lo_promo
        cryst_item = L3SnapshotItem(
            mce_id=cryst_obj.mce_id,
            layer=int(cryst_obj.layer),
            domain=cryst_obj.domain,
            epoch_id=int(cryst_obj.epoch_id),
            mass=float(cryst_obj.mass),
            complexity=float(cryst_obj.complexity),
            prime_profile=target_l3_sig.prime_profile,
            def_omega=float(cryst_obj.def_omega),
            caki=float(cryst_obj.caki),
            schema_hash=self.mass_store.get_schema_hash(mce_id) or new_pkt.schema_hash,
            content=cryst_obj.content,
        )
        return L4PromotionOutcome(
            promoted=True,
            branch_id=branch_id,
            crystallized_mce_id=mce_id,
            new_l3_epoch=self.mass_store.current_l3_epoch,
            readiness=final_readiness,
            reg_transport=reg_transport,
            signoff_request=so_req,
            signoff_certificate=cert,
            blockers=(),
            archived_l3_ids=archived_ids,
            opengi_verified=opengi_verified,
            opengi_packet=opengi_pkt,
            crystallized_item=cryst_item,
            crystallized_packet=new_pkt,
        )

    def attach_to_bus(self, bus: PrimeBusTransport) -> None:
        self._bus = bus
        bus.subscribe(BusEndpoint.OPENDI, self.handle_bus_envelope)

    def handle_bus_envelope(self, envelope: BusEnvelope) -> Any:
        if envelope.target != BusEndpoint.OPENDI:
            raise BusValidationError(f"OpenDIEngine received envelope for '{envelope.target.value}'.")

        kind = envelope.kind
        payload = envelope.payload

        if kind == MessageKind.TWO_SPEED_CONFIRM_REQ:
            if not isinstance(payload, TwoSpeedConfirmRequest):
                raise BusValidationError("TWO_SPEED_CONFIRM_REQ expects TwoSpeedConfirmRequest payload.")
            return self.confirm_hit(payload)

        if kind == MessageKind.CURATED_UPDATE_PUSH:
            if isinstance(payload, CuratedTurnPush):
                ev_in = payload.event
                if ev_in.provenance == ProvenanceTag.AI_GENERATED or ev_in.synthetic_lineage_id is not None:
                    raise BusValidationError(
                        "Theorem 7B defense-in-depth inside OpenDI: cannot ingest AI_GENERATED or synthetic lineage event."
                    )
                br = self.branches.get_or_create_branch(branch_id=payload.branch_id, domain=payload.domain_id)
                v = payload.judge_verdict
                if payload.record_as_turn:
                    grounded = ev_in.provenance in (
                        ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                        ProvenanceTag.TOOL_MEASUREMENT,
                    )
                    q_ops = ev_in.active_operators or ("What",)
                    self.branches.record_turn(
                        branch_id=payload.branch_id,
                        query=ev_in.query_text,
                        response_text=ev_in.observed_outcome,
                        query_operators=q_ops,
                        answer_operator=v.answer_operator,
                        order_score=v.order_score,
                        knowledge_score=v.knowledge_score,
                        chi_contra=v.chi_contra,
                        resolves_prior_contradiction=v.resolves_prior_contradiction,
                        external_grounded=grounded,
                        domain=payload.domain_id,
                        worker_pid=v.worker_pid,
                        rationale=v.rationale,
                    )
                if not payload.quarantined:
                    br.curated_events.append(ev_in)

                ev_active = br.session.evaluate(scope="active_conversation")
                ev_full = br.session.evaluate(scope="full_11_operators")

                lo_turn = compute_living_order(
                    caki=br.caki,
                    knowledge_score=v.knowledge_score,
                    order_score=v.order_score,
                    def_omega=br.def_omega,
                    chi_contra=v.chi_contra,
                    epsilon=0.0 if not payload.quarantined else 0.55,
                    steps_used=1,
                    step_budget=64,
                    mass_m=float(len(br.curated_events) + 1),
                    epoch_id=self.mass_store.current_l3_epoch,
                    domain_id=payload.domain_id,
                )
                self.last_living_order = lo_turn
                self._epoch_living_order[lo_turn.epoch_id] = lo_turn

                opengi_verified = True
                opengi_status = "EXACT_TRANSPORT"
                opengi_residuals: Tuple[str, ...] = ()
                if payload.candidate_packet is not None and self._bus is not None:
                    try:
                        gi_resp = self._bus.send(
                            BusEnvelope(
                                source=BusEndpoint.OPENDI,
                                target=BusEndpoint.OPENGI,
                                kind=MessageKind.ANALOGY_TRANSPORT_REQ,
                                payload=payload.candidate_packet,
                            )
                        )
                        if isinstance(gi_resp, PrimeAnalogyPacket):
                            opengi_verified = gi_resp.transport_status in (
                                TransportStatus.EXACT_TRANSPORT,
                                TransportStatus.GRADED_TRANSPORT,
                                TransportStatus.BOUNDARY_ONLY_PASS,
                            )
                            opengi_status = gi_resp.transport_status.value
                            opengi_residuals = gi_resp.reg_residuals
                    except BusRouteNotFoundError:
                        pass

                promoted = False
                crystallized_id: Optional[str] = None
                archived_ids: Tuple[str, ...] = ()
                blockers: Tuple[str, ...] = ()
                caki_dom_ok = False
                signoff_approved = False
                evolved_version: Optional[str] = None
                evolved_ids: List[str] = []
                ro_item: Optional[L3SnapshotItem] = None
                ro_pkt: Optional[PrimeAnalogyPacket] = None

                if payload.auto_promote_l4 and not payload.quarantined:
                    ref_pkt = (
                        payload.candidate_packet
                        or self.mass_store.get_packet(f"l3_{payload.domain_id}")
                        or self.mass_store.get_packet(f"l2_{payload.domain_id}")
                    )
                    if ref_pkt is not None:
                        cand_sig = DomainTypeSignature(
                            domain_id=payload.domain_id,
                            prime_profile=ref_pkt.prime_profile,
                            universe_level=ref_pkt.universe_level,
                            conservation_class=ref_pkt.conservation_class,
                            constraints=frozenset(
                                StructuralConstraint(s.lstrip("~").strip(), not s.strip().startswith("~"))
                                for s in ref_pkt.constraints_present
                                if s.strip()
                            ),
                            step_budget=ref_pkt.step_budget,
                            min_delta_t=ref_pkt.min_delta_t,
                        )
                    else:
                        cand_sig = DomainTypeSignature(
                            domain_id=payload.domain_id,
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

                    if payload.target_l3_packet is not None:
                        tp = payload.target_l3_packet
                        tgt_sig = DomainTypeSignature(
                            domain_id=payload.domain_id,
                            prime_profile=tp.prime_profile,
                            universe_level=tp.universe_level,
                            conservation_class=tp.conservation_class,
                            constraints=frozenset(
                                StructuralConstraint(s.lstrip("~").strip(), not s.strip().startswith("~"))
                                for s in tp.constraints_present
                                if s.strip()
                            ),
                            step_budget=tp.step_budget,
                            min_delta_t=tp.min_delta_t,
                        )
                    else:
                        tgt_sig = cand_sig

                    promo = self.propose_l4_promotion(
                        branch_id=payload.branch_id,
                        candidate_sig=cand_sig,
                        target_l3_sig=tgt_sig,
                        bus=self._bus,
                        l3_reference_caki=payload.l3_reference_caki,
                        human_signoff_present=payload.human_signoff_present,
                        verify_with_opengi=True,
                    )
                    promoted = promo.promoted
                    crystallized_id = promo.crystallized_mce_id
                    archived_ids = promo.archived_l3_ids
                    blockers = promo.blockers
                    caki_dom_ok = promo.readiness.caki_dominance_ok
                    signoff_approved = bool(
                        promo.signoff_certificate is not None and promo.signoff_certificate.approved
                    ) or bool(payload.human_signoff_present is True and promo.promoted)
                    if not promo.opengi_verified:
                        opengi_verified = False
                        if promo.opengi_packet is not None:
                            opengi_status = promo.opengi_packet.transport_status.value
                            opengi_residuals = promo.opengi_packet.reg_residuals
                    ro_item = promo.crystallized_item
                    ro_pkt = promo.crystallized_packet

                    if promoted and payload.auto_evolve_opengi and self._bus is not None:
                        try:
                            snap = self.export_immutable_l3_snapshot(up_to_epoch=self.mass_store.current_l3_epoch)
                            gi_evo = self._bus.send(
                                BusEnvelope(
                                    source=BusEndpoint.OPENDI,
                                    target=BusEndpoint.OPENGI,
                                    kind=MessageKind.L3_SNAPSHOT_READ_RESP,
                                    payload=snap,
                                    current_synthesis_epoch=self.mass_store.current_synthesis_epoch,
                                )
                            )
                            if isinstance(gi_evo, dict):
                                evolved_version = gi_evo.get("latest_version")
                                evolved_ids = list(gi_evo.get("evolutions", []))
                        except BusRouteNotFoundError:
                            pass

                return {
                    "accepted": not payload.quarantined,
                    "branch_id": br.branch_id,
                    "curated_count": len(br.curated_events),
                    "fulfilled_count": ev_full.fulfilled_count,
                    "missing_operators": tuple(ev_full.unfulfilled_operators),
                    "phi_comp_certified": ev_active.phi_comp_certified,
                    "full_11op_certified": ev_full.full_11op_certified,
                    "u_strict": ev_active.u_strict,
                    "u_graded": ev_active.u_graded,
                    "chi_contra": ev_active.chi_contra,
                    "c_friction": ev_active.c_friction,
                    "conversation_caki": ev_active.conversation_caki,
                    "branch_caki": br.caki,
                    "caki_dominance_ok": caki_dom_ok,
                    "signoff_approved": signoff_approved,
                    "opengi_verified": opengi_verified,
                    "opengi_transport_status": opengi_status,
                    "opengi_reg_residuals": opengi_residuals,
                    "promoted_l4_to_l3": promoted,
                    "crystallized_mce_id": crystallized_id,
                    "new_l3_epoch": self.mass_store.current_l3_epoch,
                    "archived_l3_ids": archived_ids,
                    "promotion_blockers": blockers,
                    "opengi_evolved_to_version": evolved_version,
                    "opengi_evolutions": tuple(evolved_ids),
                    "promoted_readonly_item": ro_item,
                    "promoted_readonly_packet": ro_pkt,
                    "living_order_metric": self.last_living_order.o_living if self.last_living_order else None,
                    "living_order_epoch": self.last_living_order.epoch_id if self.last_living_order else self.mass_store.current_l3_epoch,
                }

            if not isinstance(payload, L4FrictionEvent):
                raise BusValidationError("CURATED_UPDATE_PUSH expects L4FrictionEvent or CuratedTurnPush payload.")
            br = self.ingest_curated_exogenous_update(
                push_cert_id=f"opendc_{payload.event_id}",
                curated_event=payload,
            )
            lo_ev = compute_living_order(
                caki=br.caki,
                knowledge_score=0.90,
                order_score=0.90,
                def_omega=br.def_omega,
                chi_contra=float(payload.chi_contra_signal),
                epsilon=0.0,
                steps_used=1,
                step_budget=64,
                mass_m=float(len(br.curated_events) + 1),
                epoch_id=self.mass_store.current_l3_epoch,
                domain_id=br.domain,
            )
            self.last_living_order = lo_ev
            self._epoch_living_order[lo_ev.epoch_id] = lo_ev
            return {
                "accepted": True,
                "branch_id": br.branch_id,
                "curated_count": len(br.curated_events),
                "living_order_metric": lo_ev.o_living,
                "living_order_epoch": lo_ev.epoch_id,
            }

        if kind == MessageKind.ESCALATION_SYNTH_REQ:
            if not isinstance(payload, EscalationSynthRequest):
                raise BusValidationError("ESCALATION_SYNTH_REQ expects EscalationSynthRequest payload.")
            pkt = payload.target_packet
            target_sig = DomainTypeSignature(
                domain_id=pkt.domain_id,
                prime_profile=pkt.prime_profile,
                universe_level=pkt.universe_level,
                conservation_class=pkt.conservation_class,
                constraints=frozenset(
                    StructuralConstraint(s.lstrip("~").strip(), not s.strip().startswith("~"))
                    for s in pkt.constraints_present
                    if s.strip()
                ),
                step_budget=pkt.step_budget,
                min_delta_t=pkt.min_delta_t,
                omega_e_ref=float(max(-1.0, min(1.0, 2.0 * pkt.mce_gateway.caki_snapshot - 1.0))),
            )
            syn = self.answer_and_synthesize(
                query=payload.query_text,
                active_operators=payload.active_operators,
                topic_id=payload.topic_id,
                target_sig=target_sig,
                required_predicates=payload.required_predicates,
                prompt_text=payload.prompt_text,
                model_profile=payload.model_profile,
                max_new_tokens=payload.max_new_tokens,
                safety_c_inf_threshold=payload.safety_c_inf_threshold,
                use_hf_mask=True,
                incoming_packet=pkt,
                grammar_allowed_tokens=payload.grammar_allowed_tokens,
                periodic_grammar=payload.periodic_grammar,
                grammar_max_steps=payload.grammar_max_steps,
                semantic_target_tokens=payload.semantic_target_tokens,
            )
            res_reg = (
                syn.masked_hf_result.reg_residuals
                if (syn.masked_hf_result is not None and syn.masked_hf_result.reg_residuals)
                else (syn.packet.reg_residuals if syn.packet is not None else ())
            )
            return EscalationSynthResponse(
                request_id=payload.request_id,
                confirmed=not syn.abstained,
                abstained=syn.abstained,
                abstention_reason=syn.abstention_reason,
                answer_text=syn.answer_text,
                resolved_tier=syn.resolved_tier,
                underlying_tier=syn.underlying_tier,
                caki_verified=syn.caki_after,
                pgsa_classification=(syn.masked_hf_result.pgsa_classification if syn.masked_hf_result else "SAFE"),
                is_phenomenal_qualia=False,
                human_signoff_cert_id=syn.signoff_cert_id,
                missing_predicates=(
                    syn.missing_info_query.missing_predicates if syn.missing_info_query is not None else ()
                ),
                reg_residuals=res_reg,
                generated_text=(syn.masked_hf_result.generated_text if syn.masked_hf_result is not None else ""),
                token_ids=(syn.masked_hf_result.token_ids if syn.masked_hf_result is not None else ()),
                phase3_skipped=(syn.masked_hf_result.phase3_skipped if syn.masked_hf_result is not None else False),
                mean_active_tokens=(syn.masked_hf_result.mean_active_tokens if syn.masked_hf_result is not None else 0.0),
            )

        if kind == MessageKind.L3_SNAPSHOT_READ_REQ:
            up_to = payload.requested_up_to_epoch if isinstance(payload, L3SnapshotRequest) else None
            return self.export_immutable_l3_snapshot(up_to_epoch=up_to)

        if kind == MessageKind.PRIME_EVOLUTION_DELTA:
            if not isinstance(payload, PrimeConfigEvolutionDelta):
                raise BusValidationError("PRIME_EVOLUTION_DELTA expects PrimeConfigEvolutionDelta payload.")
            self.received_evolutions.append(payload)
            return {"received": True, "to_version": payload.to_version}

        return payload

    def get_role_telemetry_summary(self) -> Dict[str, Any]:
        """Summarize OpenDI role measurement: Justified Knowledge (K) enabled by P tempered by M -> O_living."""
        lo = self.last_living_order
        return {
            "model": "OpenDI",
            "role": "Justified Knowledge (K), enabled by Power (P), tempered by Mercy (M) -> Living Order",
            "l3_epoch": self.mass_store.current_l3_epoch,
            "latest_o_living": (round(lo.o_living, 6) if lo is not None else None),
            "latest_tau_mercy_disc": (round(lo.tau_mercy_disc, 6) if lo is not None else None),
            "latest_domain_id": (lo.domain_id if lo is not None else None),
            "epoch_count_tracked": len(self._epoch_living_order),
        }
