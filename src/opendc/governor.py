"""
governor.py — OpenDC Executive Governor Composing Firewall, Sign-Off SSOT, Branching & HF Mask
==============================================================================================
Owns MCE Entropy (e / Def(Omega)) and serves as the sole Human Ê Sign-Off & HF Mask gateway
on prime_bus (BusEndpoint.OPENDC).
"""

from __future__ import annotations

import threading
from typing import Any, List, Optional

from opendc.airgap_firewall import AirGapFirewall
from opendc.branching_gov import BranchingGovernor
from opendc.hf_mask.dual_mask import DualLayerHFMask
from opendc.hf_mask.inner_token_mask import InnerTokenMask
from opendc.hf_mask.outer_policy_mask import OuterHFMask
from opendc.signoff import HumanSignOffAuthority, HumanSignOffProvider
from pbi_kernel.knowledge_oracle import (
    EnoughThinkingOracleController,
    InMemoryVerifiedKnowledgeOracle,
    VerifiedKnowledgeOracle,
)
from prime_bus.errors import BusRouteNotFoundError, BusValidationError
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    EscalationSynthRequest,
    EscalationSynthResponse,
    HFMaskRequest,
    HumanSignOffRequest,
    MessageKind,
    MissingInfoQuery,
    OracleVerificationResponse,
    PrimeConfigEvolutionDelta,
)
from prime_bus.transport import PrimeBusTransport


class OpenDCGovernor:
    """
    Top-level Executive Governor for PBI v2.0.0 (`BusEndpoint.OPENDC`).
    """

    def __init__(
        self,
        human_signoff_required: bool = False,
        signoff_provider: Optional[HumanSignOffProvider] = None,
        oracle: Optional[VerifiedKnowledgeOracle] = None,
        firewall: Optional[AirGapFirewall] = None,
        branching: Optional[BranchingGovernor] = None,
        hf_mask: Optional[DualLayerHFMask] = None,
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
        self.evolution_audit_log: List[PrimeConfigEvolutionDelta] = []
        self._bus: Optional[PrimeBusTransport] = None
        self._lock = threading.RLock()

    def attach_to_bus(self, bus: PrimeBusTransport) -> None:
        self._bus = bus
        bus.subscribe(BusEndpoint.OPENDC, self.handle_bus_envelope)

    def handle_bus_envelope(self, envelope: BusEnvelope) -> Any:
        if envelope.target != BusEndpoint.OPENDC:
            raise BusValidationError(f"OpenDCGovernor received envelope for '{envelope.target.value}'.")

        kind = envelope.kind
        payload = envelope.payload

        if kind == MessageKind.L4_FRICTION_EVENT:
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
