"""
client.py — OpenCIClient (Tier 4 Search-First Interface, Two-Speed Confirm & Exogenous Friction)
=================================================================================================
Strictly enforces the Hard Air-Gap Firewall:
  - Read-only mirror cache search + TwoSpeedConfirmRequest to BusEndpoint.OPENDI
  - Escalated synthesis requests routed strictly via BusEndpoint.OPENDC
  - Provenance-tagged L4FrictionEvent emissions sent strictly to BusEndpoint.OPENDC
  - Zero direct writes to OpenDI or OpenGI, and zero raw Hugging Face access
"""

from __future__ import annotations

import datetime
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from openci.marketplace import WisdomMarketplace
from openci.profiles import ContractualDelegationCert, RequirementProfile, RequirementScopeEvaluator
from pbi_kernel.curry_howard import ConservationClass, TransportStatus
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.question_ops import QuestionOperatorParser
from pbi_kernel.role_metrics import ExogenousNatureMetricResult, compute_exogenous_mercy_nature
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    ConsilienceJudgeVerdict,
    EscalationSynthRequest,
    EscalationSynthResponse,
    L3SnapshotItem,
    L4FrictionEvent,
    MCEGatewayMetrics,
    MessageKind,
    PeriodicGrammarConstraint,
    PrimeAnalogyPacket,
    ProvenanceTag,
    RoleMeasurementTelemetry,
    TwoSpeedConfirmRequest,
    TwoSpeedConfirmResponse,
)
from prime_bus.transport import PrimeBusTransport


@dataclass(frozen=True)
class ReadOnlyMemoryEntry:
    """Read-only OpenCI index projection of an immutable OpenDI L2-L3 anchor."""

    mce_id: str
    domain: str
    layer: KnowledgeLayer
    epoch_id: int
    schema_hash: str
    coord: Tuple[float, float, float, float, float]
    prime_profile: Tuple[float, float, float, float, float]
    caki: float
    content: str
    packet: PrimeAnalogyPacket


@dataclass(frozen=True)
class OpenCIQueryResult:
    request_id: str
    query_text: str
    profile_id: str
    confirmed: bool
    abstained: bool
    abstention_reason: str
    speed_path: str
    confirm_latency_ms: float
    resolved_tier: str
    underlying_tier: str
    answer_text: str
    caki_verified: float
    hf_calls_used: int
    escalated_via_opendc: bool
    is_phenomenal_qualia: bool
    delegation_certs: Tuple[ContractualDelegationCert, ...]
    human_signoff_cert_id: Optional[str] = None
    missing_predicates: Tuple[str, ...] = ()
    generated_text: str = ""
    token_ids: Tuple[int, ...] = ()
    phase3_skipped: bool = False
    reg_residuals: Tuple[str, ...] = ()
    pgsa_classification: str = "SAFE"


@dataclass(frozen=True)
class OpenCIPromotionResult:
    """Typed outcome of submitting an OpenCI observation into OpenDC -> OpenDI -> OpenGI promotion."""

    event_id: str
    branch_id: str
    domain_id: str
    action: str
    admitted_to_opendi: bool
    forwarded_to_opendi: bool
    quarantined: bool
    theorem_7b_blocked: bool
    corollary_4_1_blocked: bool
    pending: bool
    should_update_memory: bool
    worker_pid: Optional[int]
    judge_backend: str
    is_live_model: bool
    judge_verdict: Optional[ConsilienceJudgeVerdict]
    phi_comp_certified: bool
    full_11op_certified: bool
    fulfilled_count: int
    missing_operators: Tuple[str, ...]
    u_strict: float
    u_graded: float
    chi_contra: float
    c_friction: float
    order_score: float
    knowledge_score: float
    conversation_caki: float
    opengi_verified: bool
    opengi_transport_status: str
    promoted_l4_to_l3: bool
    crystallized_mce_id: Optional[str]
    new_l3_epoch: int
    archived_l3_ids: Tuple[str, ...]
    promotion_blockers: Tuple[str, ...]
    opengi_evolved_to_version: Optional[str]
    promoted_readonly_entry: Optional[ReadOnlyMemoryEntry]
    stage_sequence: Tuple[str, ...]
    attribution_credited: bool = False


class OpenCIClient:
    """
    Tier-4 Search-First Commercial Interface (`BusEndpoint.OPENCI`).
    """

    def __init__(
        self,
        bus: PrimeBusTransport,
        marketplace: Optional[WisdomMarketplace] = None,
        scope_evaluator: Optional[RequirementScopeEvaluator] = None,
    ) -> None:
        self.bus = bus
        self.marketplace = marketplace or WisdomMarketplace()
        self.scope_evaluator = scope_evaluator or RequirementScopeEvaluator()
        self._profiles: Dict[str, RequirementProfile] = {}
        self._ro_cache: Dict[str, ReadOnlyMemoryEntry] = {}
        self._nature_epoch: int = 0
        self.last_nature_metric: Optional[ExogenousNatureMetricResult] = None

    def register_profile(self, profile: RequirementProfile) -> None:
        self._profiles[profile.profile_id] = profile

    def get_profile(self, profile_id: str) -> RequirementProfile:
        return self._profiles[profile_id]

    def list_profiles(self) -> Tuple[RequirementProfile, ...]:
        return tuple(self._profiles.values())

    def seed_read_only_cache(self, entries: Sequence[ReadOnlyMemoryEntry]) -> None:
        for entry in entries:
            self._ro_cache[entry.mce_id] = entry

    def sync_promoted_entry(self, entry: ReadOnlyMemoryEntry) -> None:
        """Cache a freshly crystallized immutable L2-L3 anchor for <1 ms read-only Two-Speed hits."""
        if entry.layer not in (KnowledgeLayer.L2_SCIENTIFIC, KnowledgeLayer.L3_CROSS_DOMAIN):
            raise ValueError(
                f"OpenCI read-only cache accepts only immutable L2-L3 entries; got {entry.layer.name}."
            )
        self._ro_cache[entry.mce_id] = entry

    def _find_best_cache_hit(
        self,
        w5: Tuple[float, float, float, float, float],
        candidate_domain: Optional[str] = None,
    ) -> Optional[ReadOnlyMemoryEntry]:
        if not self._ro_cache:
            return None
        qw = np.asarray(w5, dtype=np.float64)
        nq = float(np.linalg.norm(qw)) + 1e-12
        best: Optional[ReadOnlyMemoryEntry] = None
        best_score = -1.0
        for entry in self._ro_cache.values():
            if candidate_domain is not None and entry.domain != candidate_domain:
                continue
            pv = np.asarray(entry.prime_profile, dtype=np.float64)
            cos = float(np.dot(qw, pv) / (nq * (float(np.linalg.norm(pv)) + 1e-12)))
            score = cos * entry.caki
            if score > best_score:
                best_score = score
                best = entry
        return best

    def query(
        self,
        query_text: str,
        profile_id: str,
        candidate_domain: Optional[str] = None,
        force_miss: bool = False,
        required_predicates: Tuple[str, ...] = (),
        model_profile: str = "default",
        topic_id: Optional[str] = None,
        max_new_tokens: int = 16,
        prompt_text: Optional[str] = None,
        target_packet: Optional[PrimeAnalogyPacket] = None,
        grammar_allowed_tokens: Optional[Tuple[int, ...]] = None,
        periodic_grammar: Optional[PeriodicGrammarConstraint] = None,
        grammar_max_steps: Optional[int] = None,
        semantic_target_tokens: Optional[Tuple[int, ...]] = None,
        safety_c_inf_threshold: float = 0.65,
    ) -> OpenCIQueryResult:
        profile = self._profiles[profile_id]
        audit = self.scope_evaluator.evaluate(query_text, profile)
        if not audit.preserves_underlying_tier:
            raise RuntimeError("Tier-4 Anti-Weakening invariant violated in RequirementScopeEvaluator.")

        req_id = f"ci_q_{uuid.uuid4().hex[:10]}"
        has_custom_synth = bool(
            force_miss
            or prompt_text is not None
            or target_packet is not None
            or grammar_allowed_tokens is not None
            or periodic_grammar is not None
            or semantic_target_tokens is not None
        )
        hit = None if has_custom_synth else self._find_best_cache_hit(audit.routing.blended_w5, candidate_domain)

        # 1. Search-First Read-Only Two-Speed Confirmation with OpenDI
        if hit is not None:
            t_c0 = time.perf_counter()
            confirm_req = TwoSpeedConfirmRequest(
                request_id=req_id,
                query_text=query_text,
                active_operators=audit.routing.matched_operators,
                candidate_mce_id=hit.mce_id,
                candidate_layer=int(hit.layer),
                candidate_epoch_id=hit.epoch_id,
                candidate_schema_hash=hit.schema_hash,
                analogy_packet=hit.packet,
                requirement_profile_id=profile.profile_id,
            )
            resp: TwoSpeedConfirmResponse = self.bus.send(
                BusEnvelope(
                    source=BusEndpoint.OPENCI,
                    target=BusEndpoint.OPENDI,
                    kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
                    payload=confirm_req,
                )
            )
            roundtrip_ms = (time.perf_counter() - t_c0) * 1000.0
            if resp.confirmed and resp.speed_path == "FAST_PATH_EXACT":
                return OpenCIQueryResult(
                    request_id=req_id,
                    query_text=query_text,
                    profile_id=profile.profile_id,
                    confirmed=True,
                    abstained=False,
                    abstention_reason="",
                    speed_path=resp.speed_path,
                    confirm_latency_ms=min(roundtrip_ms, max(resp.confirm_latency_ms, 0.001)),
                    resolved_tier=audit.routing.tier.value,
                    underlying_tier=audit.routing.underlying_strictness_tier.value,
                    answer_text=hit.content,
                    caki_verified=resp.caki_verified,
                    hf_calls_used=0,
                    escalated_via_opendc=False,
                    is_phenomenal_qualia=False,
                    delegation_certs=audit.out_of_scope_delegations,
                    human_signoff_cert_id=resp.human_signoff_cert_id,
                    generated_text=hit.content,
                    phase3_skipped=True,
                    reg_residuals=resp.reg_residuals,
                    pgsa_classification="SAFE",
                )

        # 2. Miss / Graded / Tier-3 Escalation via OpenDC
        t_e0 = time.perf_counter()
        domain_use = candidate_domain or (
            target_packet.domain_id
            if target_packet is not None
            else (hit.domain if hit is not None else "Scientific_Fact_Verification")
        )
        base_pkt = (
            target_packet
            if target_packet is not None
            else (
                hit.packet
                if hit is not None
                else PrimeAnalogyPacket(
                    packet_id=f"pkt_esc_{req_id}",
                    kind=MessageKind.ESCALATION_SYNTH_REQ,
                    source=BusEndpoint.OPENCI,
                    target=BusEndpoint.OPENDC,
                    epoch_id=0,
                    universe_level=1,
                    domain_id=domain_use,
                    prime_profile=(0.24, 0.44, 0.14, 0.12, 0.06),
                    conservation_class=ConservationClass.DEDUCTIVE_LOGICAL,
                    constraints_present=(
                        "non_contradiction_invariant",
                        "empirical_grounding",
                        "falsifiable_claim",
                    ),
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
                        complexity_c=3.0,
                        entropy_def_omega=0.02,
                        caki_snapshot=0.75,
                    ),
                    proof_ref_id=None,
                    prime_config_version="v0",
                )
            )
        )
        esc_req = EscalationSynthRequest(
            request_id=req_id,
            query_text=query_text,
            prompt_text=prompt_text if prompt_text is not None else query_text,
            active_operators=audit.routing.matched_operators,
            requirement_profile_id=profile.profile_id,
            topic_id=topic_id or f"topic_{profile.profile_id}",
            target_packet=base_pkt,
            model_profile=model_profile,
            max_new_tokens=max_new_tokens,
            safety_c_inf_threshold=float(safety_c_inf_threshold),
            required_predicates=required_predicates,
            grammar_allowed_tokens=grammar_allowed_tokens,
            periodic_grammar=periodic_grammar,
            grammar_max_steps=grammar_max_steps,
            semantic_target_tokens=semantic_target_tokens,
        )
        esc_resp: EscalationSynthResponse = self.bus.send(
            BusEnvelope(
                source=BusEndpoint.OPENCI,
                target=BusEndpoint.OPENDC,
                kind=MessageKind.ESCALATION_SYNTH_REQ,
                payload=esc_req,
            )
        )
        esc_ms = (time.perf_counter() - t_e0) * 1000.0
        return OpenCIQueryResult(
            request_id=req_id,
            query_text=query_text,
            profile_id=profile.profile_id,
            confirmed=esc_resp.confirmed,
            abstained=esc_resp.abstained,
            abstention_reason=esc_resp.abstention_reason,
            speed_path="DEEP_ESCALATED" if not esc_resp.abstained else "ABSTAINED_REQUIRES_OPENDC",
            confirm_latency_ms=esc_ms,
            resolved_tier=audit.routing.tier.value,
            underlying_tier=esc_resp.underlying_tier,
            answer_text=esc_resp.answer_text,
            caki_verified=esc_resp.caki_verified,
            hf_calls_used=0 if esc_resp.abstained else 1,
            escalated_via_opendc=True,
            is_phenomenal_qualia=False,
            delegation_certs=audit.out_of_scope_delegations,
            human_signoff_cert_id=esc_resp.human_signoff_cert_id,
            missing_predicates=esc_resp.missing_predicates,
            generated_text=esc_resp.generated_text,
            token_ids=esc_resp.token_ids,
            phase3_skipped=esc_resp.phase3_skipped,
            reg_residuals=esc_resp.reg_residuals,
            pgsa_classification=esc_resp.pgsa_classification,
        )

    def emit_friction(
        self,
        profile_id: str,
        query_text: str,
        observed_outcome: str,
        provenance: ProvenanceTag,
        session_id: str = "cli_sess",
        active_operators: Tuple[str, ...] = ("What",),
        synthetic_lineage_id: Optional[str] = None,
        measured_def_omega: float = 0.02,
        chi_contra_signal: float = 0.0,
        attributed_pattern_id: Optional[str] = None,
        contributor_id: str = "exogenous_sensor",
        k_d_improvement: float = 0.05,
    ) -> Dict[str, Any]:
        """Emit provenance-tagged L4FrictionEvent strictly to OpenDC (never OpenDI/OpenGI)."""
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        src_ep = self._nature_epoch
        obs_ep = src_ep + 1
        self._nature_epoch = obs_ep
        nat = compute_exogenous_mercy_nature(
            measured_def_omega=float(measured_def_omega),
            chi_contra_signal=float(chi_contra_signal),
            active_operators_count=max(1, len(active_operators)),
            total_operators=11,
            provenance_verified=provenance in (
                ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                ProvenanceTag.TOOL_MEASUREMENT,
            ),
            source_epoch_t=src_ep,
            observed_epoch_t_plus_dt=obs_ep,
        )
        self.last_nature_metric = nat
        ci_telemetry = RoleMeasurementTelemetry(
            model_role="OPENCI",
            primary_metric_name="m_res_ci",
            primary_metric_value=nat.m_res_ci,
            secondary_metric_name="j_res_ci",
            secondary_metric_value=nat.j_res_ci,
            epoch_id=obs_ep,
            source_epoch_t=src_ep,
            observed_epoch_t_plus_dt=obs_ep,
            requested_epsilon_res=nat.requested_epsilon_res,
            peace_op=nat.peace_op,
            cognitive_drift_delta=nat.cognitive_drift_delta,
            recommended_action="CALIBRATE_MERCY_NATURE_RESOLUTION",
            mode="active",
        )
        ev = L4FrictionEvent(
            event_id=f"fr_{uuid.uuid4().hex[:10]}",
            timestamp_utc=ts,
            session_id=session_id,
            requirement_profile_id=profile_id,
            query_text=query_text,
            active_operators=active_operators,
            observed_outcome=observed_outcome,
            provenance=provenance,
            synthetic_lineage_id=synthetic_lineage_id,
            measured_def_omega=float(measured_def_omega),
            chi_contra_signal=float(chi_contra_signal),
            attributed_pattern_id=attributed_pattern_id,
            role_telemetry=ci_telemetry,
        )
        res = self.bus.send(
            BusEnvelope(
                source=BusEndpoint.OPENCI,
                target=BusEndpoint.OPENDC,
                kind=MessageKind.L4_FRICTION_EVENT,
                payload=ev,
            )
        )
        credited = False
        if isinstance(res, dict) and res.get("admitted_to_opendi") is True and attributed_pattern_id:
            rec = self.marketplace.record_friction_attribution(
                event=ev,
                contributor_id=contributor_id,
                k_d_improvement=k_d_improvement,
            )
            credited = rec is not None
        out = dict(res) if isinstance(res, dict) else {"raw": res}
        out["event_id"] = ev.event_id
        out["attribution_credited"] = credited
        return out

    def promote_observation(
        self,
        profile_id: str,
        query_text: str,
        observed_outcome: str,
        provenance: ProvenanceTag = ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        session_id: str = "cli_sess",
        branch_id: Optional[str] = None,
        domain_id: Optional[str] = None,
        active_operators: Optional[Tuple[str, ...]] = None,
        synthetic_lineage_id: Optional[str] = None,
        measured_def_omega: float = 0.02,
        chi_contra_signal: float = 0.0,
        attributed_pattern_id: Optional[str] = None,
        contributor_id: str = "exogenous_sensor",
        k_d_improvement: float = 0.05,
        auto_promote_l4: bool = False,
        auto_evolve_opengi: bool = False,
        await_background_judge: bool = True,
        human_signoff_present: Optional[bool] = None,
        l3_reference_caki: Optional[float] = None,
        reference_anchors: Optional[Tuple[str, ...]] = None,
        candidate_packet: Optional[PrimeAnalogyPacket] = None,
        target_l3_packet: Optional[PrimeAnalogyPacket] = None,
        auto_sync_cache: bool = True,
    ) -> OpenCIPromotionResult:
        """
        Submit an OpenCI observation strictly through OpenDC -> OpenDI -> OpenGI:
          - Zero direct OpenCI -> OpenDI/OpenGI writes (routes L4_FRICTION_EVENT -> OpenDC ONLY)
          - Runs Consilience Judge inside OpenDC background worker
          - Drives OpenDI L4 0/11->11/11 testing, OpenGI Tier-1 verification, L4->L3 crystallization,
            stratified OpenGI evolution, and read-only OpenCI cache synchronization
        """
        eff_domain = domain_id or (
            candidate_packet.domain_id if candidate_packet is not None else profile_id
        )
        eff_branch = branch_id or f"l4_{session_id}"
        if active_operators:
            eff_ops = tuple(active_operators)
        else:
            parsed_ops, _, _, _ = QuestionOperatorParser.parse_query(query_text)
            eff_ops = tuple(op.name for op in parsed_ops) if parsed_ops else ("What",)

        if reference_anchors is not None:
            eff_refs = tuple(reference_anchors)
        else:
            eff_refs = tuple(
                e.content
                for e in self._ro_cache.values()
                if e.domain == eff_domain and e.content.strip()
            )[:4]

        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        src_ep = self._nature_epoch
        obs_ep = src_ep + 1
        self._nature_epoch = obs_ep
        nat = compute_exogenous_mercy_nature(
            measured_def_omega=float(measured_def_omega),
            chi_contra_signal=float(chi_contra_signal),
            active_operators_count=max(1, len(eff_ops)),
            total_operators=11,
            provenance_verified=provenance in (
                ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                ProvenanceTag.TOOL_MEASUREMENT,
            ),
            source_epoch_t=src_ep,
            observed_epoch_t_plus_dt=obs_ep,
        )
        self.last_nature_metric = nat
        ci_telemetry = RoleMeasurementTelemetry(
            model_role="OPENCI",
            primary_metric_name="m_res_ci",
            primary_metric_value=nat.m_res_ci,
            secondary_metric_name="j_res_ci",
            secondary_metric_value=nat.j_res_ci,
            epoch_id=obs_ep,
            source_epoch_t=src_ep,
            observed_epoch_t_plus_dt=obs_ep,
            requested_epsilon_res=nat.requested_epsilon_res,
            peace_op=nat.peace_op,
            cognitive_drift_delta=nat.cognitive_drift_delta,
            recommended_action="CALIBRATE_MERCY_NATURE_RESOLUTION",
            mode="active",
        )
        ev = L4FrictionEvent(
            event_id=f"fr_{uuid.uuid4().hex[:10]}",
            timestamp_utc=ts,
            session_id=session_id,
            requirement_profile_id=profile_id,
            query_text=query_text,
            active_operators=eff_ops,
            observed_outcome=observed_outcome,
            provenance=provenance,
            synthetic_lineage_id=synthetic_lineage_id,
            measured_def_omega=float(measured_def_omega),
            chi_contra_signal=float(chi_contra_signal),
            attributed_pattern_id=attributed_pattern_id,
            branch_id=eff_branch,
            domain_id=eff_domain,
            record_as_turn=True,
            auto_promote_l4=bool(auto_promote_l4),
            auto_evolve_opengi=bool(auto_evolve_opengi),
            await_background_judge=bool(await_background_judge),
            human_signoff_present=human_signoff_present,
            l3_reference_caki=l3_reference_caki,
            reference_anchors=eff_refs,
            candidate_packet=candidate_packet,
            target_l3_packet=target_l3_packet,
            role_telemetry=ci_telemetry,
        )
        raw = self.bus.send(
            BusEnvelope(
                source=BusEndpoint.OPENCI,
                target=BusEndpoint.OPENDC,
                kind=MessageKind.L4_FRICTION_EVENT,
                payload=ev,
            )
        )
        res = dict(raw) if isinstance(raw, dict) else {}

        credited = False
        if res.get("admitted_to_opendi") is True and attributed_pattern_id:
            rec = self.marketplace.record_friction_attribution(
                event=ev,
                contributor_id=contributor_id,
                k_d_improvement=k_d_improvement,
            )
            credited = rec is not None

        ro_entry: Optional[ReadOnlyMemoryEntry] = None
        ro_item = res.get("promoted_readonly_item")
        ro_pkt = res.get("promoted_readonly_packet")
        if isinstance(ro_item, L3SnapshotItem) and isinstance(ro_pkt, PrimeAnalogyPacket):
            ro_entry = ReadOnlyMemoryEntry(
                mce_id=ro_item.mce_id,
                domain=ro_item.domain,
                layer=KnowledgeLayer(ro_item.layer),
                epoch_id=ro_item.epoch_id,
                schema_hash=ro_item.schema_hash,
                coord=ro_item.prime_profile,
                prime_profile=ro_item.prime_profile,
                caki=ro_item.caki,
                content=ro_item.content,
                packet=ro_pkt,
            )
            if auto_sync_cache:
                self.sync_promoted_entry(ro_entry)

        jv = res.get("judge_verdict")
        return OpenCIPromotionResult(
            event_id=ev.event_id,
            branch_id=str(res.get("branch_id", eff_branch)),
            domain_id=str(res.get("domain_id", eff_domain)),
            action=str(res.get("action", "UNKNOWN")),
            admitted_to_opendi=bool(res.get("admitted_to_opendi", False)),
            forwarded_to_opendi=bool(res.get("forwarded_to_opendi", False)),
            quarantined=bool(res.get("quarantined", False)),
            theorem_7b_blocked=bool(res.get("theorem_7b_blocked", False)),
            corollary_4_1_blocked=bool(res.get("corollary_4_1_blocked", False)),
            pending=bool(res.get("pending", False)),
            should_update_memory=bool(res.get("should_update_memory", False)),
            worker_pid=res.get("worker_pid"),
            judge_backend=str(res.get("judge_backend", "none")),
            is_live_model=bool(res.get("is_live_model", False)),
            judge_verdict=jv if isinstance(jv, ConsilienceJudgeVerdict) else None,
            phi_comp_certified=bool(res.get("phi_comp_certified", False)),
            full_11op_certified=bool(res.get("full_11op_certified", False)),
            fulfilled_count=int(res.get("fulfilled_count", 0)),
            missing_operators=tuple(res.get("missing_operators", ())),
            u_strict=float(res.get("u_strict", 0.0)),
            u_graded=float(res.get("u_graded", 0.0)),
            chi_contra=float(res.get("chi_contra", 0.0)),
            c_friction=float(res.get("c_friction", 0.0)),
            order_score=float(res.get("order_score", 0.0)),
            knowledge_score=float(res.get("knowledge_score", 0.0)),
            conversation_caki=float(res.get("conversation_caki", 0.0)),
            opengi_verified=bool(res.get("opengi_verified", True)),
            opengi_transport_status=str(res.get("opengi_transport_status", "EXACT_TRANSPORT")),
            promoted_l4_to_l3=bool(res.get("promoted_l4_to_l3", False)),
            crystallized_mce_id=res.get("crystallized_mce_id"),
            new_l3_epoch=int(res.get("new_l3_epoch", 0)),
            archived_l3_ids=tuple(res.get("archived_l3_ids", ())),
            promotion_blockers=tuple(res.get("promotion_blockers", ())),
            opengi_evolved_to_version=res.get("opengi_evolved_to_version"),
            promoted_readonly_entry=ro_entry,
            stage_sequence=tuple(res.get("stage_sequence", ())),
            attribution_credited=credited,
        )

    def get_role_telemetry_summary(self) -> Dict[str, Any]:
        """Summarize OpenCI role measurement: Mercy-Nature* resolution (M_res_ci, J_res_ci)."""
        nat = self.last_nature_metric
        return {
            "model": "OpenCI",
            "role": "Justified Order at t (O), enabled by Knowledge (K), tempered by Power (P) -> Mercy-Nature* Resolution & Justice",
            "nature_epoch": self._nature_epoch,
            "m_res_ci": (round(nat.m_res_ci, 6) if nat is not None else None),
            "j_res_ci": (round(nat.j_res_ci, 6) if nat is not None else None),
            "peace_op": (round(nat.peace_op, 6) if nat is not None else None),
            "cognitive_drift_delta": (round(nat.cognitive_drift_delta, 6) if nat is not None else None),
            "requested_epsilon_res": (round(nat.requested_epsilon_res, 6) if nat is not None else None),
            "perspective_coverage": (round(nat.perspective_coverage, 6) if nat is not None else None),
            "source_epoch_t": (nat.source_epoch_t if nat is not None else None),
            "observed_epoch_t_plus_dt": (nat.observed_epoch_t_plus_dt if nat is not None else None),
        }
