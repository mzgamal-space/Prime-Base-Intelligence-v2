"""
governor.py — OpenDC Executive Governor Composing Firewall, Sign-Off SSOT, Branching & HF Mask
==============================================================================================
Owns MCE Entropy (e / Def(Omega)) and serves as the sole Human Ê Sign-Off & HF Mask gateway
on prime_bus (BusEndpoint.OPENDC).
"""

from __future__ import annotations

from concurrent.futures import Future
import threading
from typing import Any, Dict, List, Literal, Optional, Tuple

from opendc.airgap_firewall import AirGapFirewall
from opendc.branching_gov import BranchingGovernor
from opendc.consilience_judge import (
    BackgroundConsilienceExecutor,
    ConsilienceLLMJudge,
    ConsilienceRouter,
    JudgeScore,
    JudgeTurnPayload,
    JudgeWorkerConfig,
    judge_score_to_verdict,
)
from opendc.hf_mask.dual_mask import DualLayerHFMask
from opendc.hf_mask.inner_token_mask import InnerTokenMask
from opendc.hf_mask.outer_policy_mask import OuterHFMask
from opendc.signoff import HumanSignOffAuthority, HumanSignOffProvider
from pbi_kernel.knowledge_oracle import (
    EnoughThinkingOracleController,
    InMemoryVerifiedKnowledgeOracle,
    VerifiedKnowledgeOracle,
)
from pbi_kernel.question_ops import QuestionOperatorParser
from prime_bus.errors import BusRouteNotFoundError, BusValidationError
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    CuratedTurnPush,
    EscalationSynthRequest,
    EscalationSynthResponse,
    HFMaskRequest,
    HumanSignOffRequest,
    L3SnapshotRequest,
    L3SnapshotResponse,
    L4FrictionEvent,
    MessageKind,
    MissingInfoQuery,
    OracleVerificationResponse,
    PrimeConfigEvolutionDelta,
    ProvenanceTag,
)
from prime_bus.transport import PrimeBusTransport


class OpenDCGovernor:
    """
    Top-level Executive Governor for PBI (`BusEndpoint.OPENDC`), hosting the Air-Gap
    Firewall, Dual-Layer HF Mask, Human Ê Sign-Off SSOT, Branching Governor, and live
    background Consilience Judge driving `OpenCI -> OpenDC -> OpenDI -> OpenGI`.
    """

    def __init__(
        self,
        human_signoff_required: bool = False,
        signoff_provider: Optional[HumanSignOffProvider] = None,
        oracle: Optional[VerifiedKnowledgeOracle] = None,
        firewall: Optional[AirGapFirewall] = None,
        branching: Optional[BranchingGovernor] = None,
        hf_mask: Optional[DualLayerHFMask] = None,
        judge: Optional[ConsilienceLLMJudge] = None,
        judge_worker_config: Optional[JudgeWorkerConfig] = None,
        executor_backend: Literal["process", "thread", "auto"] = "process",
        strict_live_judge: bool = True,
        allow_offline_mock: bool = False,
        consilience_router: Optional[ConsilienceRouter] = None,
    ) -> None:
        self.signoff = HumanSignOffAuthority(
            human_signoff_required=human_signoff_required,
            provider=signoff_provider,
        )
        self.firewall = firewall or AirGapFirewall()
        self.branching = branching or BranchingGovernor(human_signoff_required=human_signoff_required)
        if hf_mask is not None:
            self.hf_mask = hf_mask
        else:
            outer = OuterHFMask(signoff_authority=self.signoff)
            inner = InnerTokenMask(human_signoff_required=human_signoff_required)
            self.hf_mask = DualLayerHFMask(outer_mask=outer, inner_mask=inner)
        self.oracle: VerifiedKnowledgeOracle = oracle or InMemoryVerifiedKnowledgeOracle()
        self.oracle_controller = EnoughThinkingOracleController(oracle=self.oracle)
        self.consilience_router = consilience_router or ConsilienceRouter()
        self._executor_backend: Literal["process", "thread", "auto"] = executor_backend
        self._strict_live_judge: bool = bool(strict_live_judge)
        self._allow_offline_mock: bool = bool(allow_offline_mock)
        self.consilience_executor: Optional[BackgroundConsilienceExecutor] = None
        if judge is not None or judge_worker_config is not None:
            self.consilience_executor = BackgroundConsilienceExecutor(
                worker_config=judge_worker_config,
                inline_judge=judge,
                backend_mode=executor_backend,
                strict_live_judge=self._strict_live_judge,
                allow_offline_mock=self._allow_offline_mock,
            )
        self._branch_prior_turns: Dict[str, List[Tuple[str, str]]] = {}
        self._pending_promotions: List[Tuple[Future, L4FrictionEvent, str, str]] = []
        self.evolution_audit_log: List[PrimeConfigEvolutionDelta] = []
        self._bus: Optional[PrimeBusTransport] = None
        self._lock = threading.RLock()

    def _ensure_consilience_executor(self) -> BackgroundConsilienceExecutor:
        with self._lock:
            if self.consilience_executor is None:
                self.consilience_executor = BackgroundConsilienceExecutor(
                    backend_mode=self._executor_backend,
                    strict_live_judge=self._strict_live_judge,
                    allow_offline_mock=self._allow_offline_mock,
                )
            return self.consilience_executor

    def _collect_reference_anchors(self, event: L4FrictionEvent, domain_id: str) -> Tuple[str, ...]:
        anchors: List[str] = [str(a).strip() for a in event.reference_anchors if str(a).strip()]
        if self._bus is not None:
            try:
                snap = self._bus.send(
                    BusEnvelope(
                        source=BusEndpoint.OPENDC,
                        target=BusEndpoint.OPENDI,
                        kind=MessageKind.L3_SNAPSHOT_READ_REQ,
                        payload=L3SnapshotRequest(requested_up_to_epoch=-1, requester=BusEndpoint.OPENDC),
                    )
                )
                if isinstance(snap, L3SnapshotResponse):
                    domain_items = [it for it in snap.items if it.domain == domain_id and it.content.strip()]
                    other_items = [it for it in snap.items if it.domain != domain_id and it.content.strip()]
                    for it in domain_items + other_items:
                        c = it.content.strip()
                        if c and c not in anchors:
                            anchors.append(c)
                        if len(anchors) >= 6:
                            break
            except BusRouteNotFoundError:
                pass
        return tuple(anchors[:6])

    def _settle_judged_promotion(
        self,
        payload: L4FrictionEvent,
        branch_id: str,
        domain_id: str,
        score: JudgeScore,
    ) -> Dict[str, Any]:
        eff_chi = max(0.0, float(score.chi_contra)) + max(0.0, float(payload.chi_contra_signal))
        eff_def = float(payload.measured_def_omega)
        if eff_chi > 0.0 or score.order_score < 0.70 or score.knowledge_score < 0.70:
            eff_def = max(eff_def, 0.30)

        eval_event = L4FrictionEvent(
            event_id=payload.event_id,
            timestamp_utc=payload.timestamp_utc,
            session_id=payload.session_id,
            requirement_profile_id=payload.requirement_profile_id,
            query_text=payload.query_text,
            active_operators=payload.active_operators,
            observed_outcome=payload.observed_outcome,
            provenance=payload.provenance,
            synthetic_lineage_id=payload.synthetic_lineage_id,
            measured_def_omega=eff_def,
            chi_contra_signal=eff_chi,
            attributed_pattern_id=payload.attributed_pattern_id,
        )
        fw_dec = self.firewall.inspect_friction_event(eval_event)
        is_defective = bool(
            eff_chi > 0.0 or score.order_score < 0.70 or score.knowledge_score < 0.70 or fw_dec.quarantined
        )

        verdict = judge_score_to_verdict(
            JudgeScore(
                chi_contra=eff_chi,
                order_score=score.order_score,
                knowledge_score=score.knowledge_score,
                answer_operator=score.answer_operator,
                resolves_prior_contradiction=score.resolves_prior_contradiction,
                judge_backend=score.judge_backend,
                is_live_model=score.is_live_model,
                worker_pid=score.worker_pid,
                rationale=score.rationale,
            )
        )
        push = CuratedTurnPush(
            push_cert_id=f"opendc_judged_{payload.event_id}",
            event=payload,
            branch_id=branch_id,
            domain_id=domain_id,
            judge_verdict=verdict,
            record_as_turn=True,
            quarantined=is_defective,
            auto_promote_l4=payload.auto_promote_l4,
            auto_evolve_opengi=payload.auto_evolve_opengi,
            human_signoff_present=payload.human_signoff_present,
            l3_reference_caki=payload.l3_reference_caki,
            candidate_packet=payload.candidate_packet,
            target_l3_packet=payload.target_l3_packet,
        )

        di_resp: Dict[str, Any] = {}
        forwarded = False
        if self._bus is not None:
            try:
                raw_di = self._bus.send(
                    BusEnvelope(
                        source=BusEndpoint.OPENDC,
                        target=BusEndpoint.OPENDI,
                        kind=MessageKind.CURATED_UPDATE_PUSH,
                        payload=push,
                    )
                )
                if isinstance(raw_di, dict):
                    di_resp = raw_di
                forwarded = True
            except BusRouteNotFoundError:
                forwarded = False

        if not is_defective:
            with self._lock:
                self._branch_prior_turns.setdefault(branch_id, []).append(
                    (payload.query_text, payload.observed_outcome)
                )

        if di_resp.get("promoted_l4_to_l3"):
            action = "PROMOTE_L4_TO_L3_ANCHOR"
            should_update_memory = True
        elif is_defective:
            action = "QUARANTINE_CONTRADICTION_OR_DEFECT"
            should_update_memory = False
        elif score.resolves_prior_contradiction:
            action = "RESOLVE_PRIOR_CONTRADICTION"
            should_update_memory = True
        elif (
            payload.auto_promote_l4
            and di_resp.get("full_11op_certified")
            and di_resp.get("caki_dominance_ok")
            and not di_resp.get("signoff_approved")
        ):
            action = "HOLD_L3_FOR_HUMAN_SIGNOFF"
            should_update_memory = True
        else:
            action = "UPDATE_L4_TOPIC_BRANCH"
            should_update_memory = True

        stage_seq: List[str] = [
            "1_OpenCI_Collect",
            "2_OpenDC_AirGap_BG_Judge",
            "3_OpenDI_L4_Test_And_OpenGI_Verify",
            "4_OpenDC_Decide_And_Return",
        ]
        if di_resp.get("opengi_evolved_to_version"):
            stage_seq.append("5_OpenGI_Stratified_Evolution")

        out = fw_dec.to_dict()
        out.update(di_resp)
        out.update(
            {
                "forwarded_to_opendi": forwarded,
                "pending": False,
                "branch_id": branch_id,
                "domain_id": domain_id,
                "action": action,
                "should_update_memory": should_update_memory,
                "worker_pid": score.worker_pid,
                "judge_backend": score.judge_backend,
                "is_live_model": score.is_live_model,
                "judge_verdict": verdict,
                "chi_contra": float(di_resp.get("chi_contra", eff_chi)),
                "order_score": float(score.order_score),
                "knowledge_score": float(score.knowledge_score),
                "stage_sequence": tuple(stage_seq),
            }
        )
        return out

    def flush_background(self, timeout_s: float = 120.0) -> List[Dict[str, Any]]:
        """Await and settle all async background Consilience futures dispatched by OpenDC."""
        with self._lock:
            pending = list(self._pending_promotions)
            self._pending_promotions.clear()
        settled: List[Dict[str, Any]] = []
        for fut, payload, branch_id, domain_id in pending:
            score = fut.result(timeout=timeout_s)
            settled.append(self._settle_judged_promotion(payload, branch_id, domain_id, score))
        return settled

    def close(self) -> None:
        with self._lock:
            ex = self.consilience_executor
        if ex is not None:
            ex.shutdown(wait=False)

    def attach_to_bus(self, bus: PrimeBusTransport) -> None:
        self._bus = bus
        bus.subscribe(BusEndpoint.OPENDC, self.handle_bus_envelope)

    def handle_bus_envelope(self, envelope: BusEnvelope) -> Any:
        if envelope.target != BusEndpoint.OPENDC:
            raise BusValidationError(f"OpenDCGovernor received envelope for '{envelope.target.value}'.")

        kind = envelope.kind
        payload = envelope.payload

        if kind == MessageKind.L4_FRICTION_EVENT:
            if not isinstance(payload, L4FrictionEvent):
                raise BusValidationError("L4_FRICTION_EVENT expects L4FrictionEvent payload.")

            if not payload.record_as_turn:
                decision = self.firewall.inspect_friction_event(payload)
                res_dict = decision.to_dict()
                forwarded = False
                if decision.admitted_to_opendi and self._bus is not None:
                    try:
                        self._bus.send(
                            BusEnvelope(
                                source=BusEndpoint.OPENDC,
                                target=BusEndpoint.OPENDI,
                                kind=MessageKind.CURATED_UPDATE_PUSH,
                                payload=payload,
                            )
                        )
                        forwarded = True
                    except BusRouteNotFoundError:
                        forwarded = False
                res_dict["forwarded_to_opendi"] = forwarded
                return res_dict

            # Full Air-Gapped Promotion Pipeline (record_as_turn=True)
            if payload.provenance == ProvenanceTag.AI_GENERATED or payload.synthetic_lineage_id is not None:
                dec_7b = self.firewall.inspect_friction_event(payload)
                out_7b = dec_7b.to_dict()
                out_7b.update(
                    {
                        "forwarded_to_opendi": False,
                        "pending": False,
                        "branch_id": payload.branch_id or f"l4_{payload.session_id}",
                        "domain_id": payload.domain_id or payload.requirement_profile_id or "General",
                        "action": "QUARANTINE_THEOREM_7B_SYNTHETIC",
                        "should_update_memory": False,
                        "stage_sequence": ("1_OpenCI_Collect", "2_OpenDC_AirGap_Block"),
                    }
                )
                return out_7b

            branch_id = payload.branch_id or f"l4_{payload.session_id}"
            domain_id = payload.domain_id or payload.requirement_profile_id or "General"
            q_ops = payload.active_operators
            if not q_ops:
                parsed_ops, _, _, _ = QuestionOperatorParser.parse_query(payload.query_text)
                q_ops = tuple(op.name for op in parsed_ops) if parsed_ops else ("What",)
            mce_anchors = self._collect_reference_anchors(payload, domain_id)
            with self._lock:
                prior_turns = tuple(self._branch_prior_turns.get(branch_id, [])[-4:])
            external_grounded = payload.provenance in (
                ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                ProvenanceTag.TOOL_MEASUREMENT,
            )
            turn_payload = JudgeTurnPayload(
                query=payload.query_text,
                response_text=payload.observed_outcome,
                query_operators=q_ops,
                prior_turns=prior_turns,
                mce_anchors=mce_anchors,
                external_grounded=external_grounded,
            )
            executor = self._ensure_consilience_executor()
            fut = executor.submit_turn(turn_payload)
            if not payload.await_background_judge:
                with self._lock:
                    self._pending_promotions.append((fut, payload, branch_id, domain_id))
                return {
                    "event_id": payload.event_id,
                    "branch_id": branch_id,
                    "domain_id": domain_id,
                    "admitted_to_opendi": False,
                    "quarantined": False,
                    "theorem_7b_blocked": False,
                    "corollary_4_1_blocked": False,
                    "forwarded_to_opendi": False,
                    "pending": True,
                    "action": "PENDING_BACKGROUND_OPENGI",
                    "should_update_memory": False,
                    "stage_sequence": (
                        "1_OpenCI_Collect",
                        "2_OpenDC_AirGap_Dispatch_BG_Judge",
                    ),
                }
            score = fut.result(timeout=240.0)
            return self._settle_judged_promotion(payload, branch_id, domain_id, score)

        if kind == MessageKind.HF_MASK_REQ:
            return self.hf_mask.execute(payload)

        if kind in (MessageKind.HUMAN_SIGNOFF_REQ, MessageKind.L4_TO_L3_PROPOSAL):
            if not isinstance(payload, HumanSignOffRequest):
                raise BusValidationError(f"{kind.value} expects HumanSignOffRequest payload.")
            return self.signoff.request_signoff(payload)

        if kind == MessageKind.ESCALATION_SYNTH_REQ:
            if not isinstance(payload, EscalationSynthRequest):
                raise BusValidationError("ESCALATION_SYNTH_REQ expects EscalationSynthRequest payload.")
            tmp_hf_req = HFMaskRequest(
                request_id=payload.request_id,
                model_profile=payload.model_profile,
                prompt_redacted=payload.prompt_text,
                query_text=payload.query_text,
                active_operators=payload.active_operators,
                target_packet=payload.target_packet,
                max_new_tokens=payload.max_new_tokens,
                grammar_allowed_tokens=payload.grammar_allowed_tokens,
                semantic_target_tokens=payload.semantic_target_tokens,
                safety_c_inf_threshold=payload.safety_c_inf_threshold,
                periodic_grammar=payload.periodic_grammar,
                grammar_max_steps=payload.grammar_max_steps,
            )
            audit = self.hf_mask.outer.audit_request(tmp_hf_req)
            if not audit.allowed:
                return EscalationSynthResponse(
                    request_id=payload.request_id,
                    confirmed=False,
                    abstained=True,
                    abstention_reason=audit.abstention_reason,
                    answer_text="",
                    resolved_tier=audit.routing.tier.value,
                    underlying_tier=audit.routing.underlying_strictness_tier.value,
                    caki_verified=float(payload.target_packet.mce_gateway.caki_snapshot),
                    pgsa_classification="SAFE",
                    is_phenomenal_qualia=False,
                    human_signoff_cert_id=(audit.signoff_certificate.cert_id if audit.signoff_certificate else None),
                    missing_predicates=(),
                    reg_residuals=payload.target_packet.reg_residuals,
                    generated_text="",
                    token_ids=(),
                    phase3_skipped=True,
                    mean_active_tokens=0.0,
                )

            sanitized_req = EscalationSynthRequest(
                request_id=payload.request_id,
                query_text=payload.query_text,
                prompt_text=audit.sanitized_prompt,
                active_operators=payload.active_operators,
                requirement_profile_id=payload.requirement_profile_id,
                topic_id=payload.topic_id,
                target_packet=payload.target_packet,
                model_profile=payload.model_profile,
                max_new_tokens=payload.max_new_tokens,
                safety_c_inf_threshold=payload.safety_c_inf_threshold,
                required_predicates=payload.required_predicates,
                grammar_allowed_tokens=payload.grammar_allowed_tokens,
                periodic_grammar=payload.periodic_grammar,
                grammar_max_steps=payload.grammar_max_steps,
                semantic_target_tokens=payload.semantic_target_tokens,
            )
            if self._bus is not None:
                try:
                    return self._bus.send(
                        BusEnvelope(
                            source=BusEndpoint.OPENDC,
                            target=BusEndpoint.OPENDI,
                            kind=MessageKind.ESCALATION_SYNTH_REQ,
                            payload=sanitized_req,
                        )
                    )
                except BusRouteNotFoundError:
                    pass

            masked = self.hf_mask.execute(
                HFMaskRequest(
                    request_id=payload.request_id,
                    model_profile=payload.model_profile,
                    prompt_redacted=audit.sanitized_prompt,
                    query_text=payload.query_text,
                    active_operators=payload.active_operators,
                    target_packet=payload.target_packet,
                    max_new_tokens=payload.max_new_tokens,
                    grammar_allowed_tokens=payload.grammar_allowed_tokens,
                    semantic_target_tokens=payload.semantic_target_tokens,
                    safety_c_inf_threshold=payload.safety_c_inf_threshold,
                    periodic_grammar=payload.periodic_grammar,
                    grammar_max_steps=payload.grammar_max_steps,
                )
            )
            return EscalationSynthResponse(
                request_id=payload.request_id,
                confirmed=not masked.abstained,
                abstained=masked.abstained,
                abstention_reason=masked.abstention_reason,
                answer_text=masked.generated_text,
                resolved_tier=audit.routing.tier.value,
                underlying_tier=audit.routing.underlying_strictness_tier.value,
                caki_verified=float(payload.target_packet.mce_gateway.caki_snapshot),
                pgsa_classification=masked.pgsa_classification,
                is_phenomenal_qualia=False,
                human_signoff_cert_id=masked.human_signoff_cert_id,
                missing_predicates=(),
                reg_residuals=masked.reg_residuals if masked.reg_residuals else payload.target_packet.reg_residuals,
                generated_text=masked.generated_text,
                token_ids=masked.token_ids,
                phase3_skipped=masked.phase3_skipped,
                mean_active_tokens=masked.mean_active_tokens,
            )

        if kind == MessageKind.PRIME_EVOLUTION_DELTA:
            if not isinstance(payload, PrimeConfigEvolutionDelta):
                raise BusValidationError("PRIME_EVOLUTION_DELTA expects PrimeConfigEvolutionDelta payload.")
            with self._lock:
                self.evolution_audit_log.append(payload)
            return {
                "accepted": True,
                "evolution_id": payload.evolution_id,
                "from_version": payload.from_version,
                "to_version": payload.to_version,
            }

        if kind == MessageKind.MISSING_INFO_QUERY:
            if not isinstance(payload, MissingInfoQuery):
                raise BusValidationError("MISSING_INFO_QUERY expects MissingInfoQuery payload.")
            verdict = self.oracle_controller.evaluate_step(
                step_idx=2,
                domain_id=payload.domain_id,
                required_predicates=payload.missing_predicates,
                I_nc=420.0,
                missing_operators=(),
            )
            return OracleVerificationResponse(
                query_id=payload.query_id,
                action=verdict.action,
                corroborated_coverage=verdict.corroborated_coverage,
                matched_evidence_ids=verdict.matched_evidence_ids,
                missing_predicates=(
                    verdict.missing_info.missing_predicates if verdict.missing_info is not None else ()
                ),
                rationale=verdict.rationale,
            )

        raise BusValidationError(f"OpenDCGovernor does not handle MessageKind '{kind.value}'.")
