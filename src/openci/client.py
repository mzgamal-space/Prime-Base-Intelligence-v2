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
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    EscalationSynthRequest,
    EscalationSynthResponse,
    L4FrictionEvent,
    MCEGatewayMetrics,
    MessageKind,
    PeriodicGrammarConstraint,
    PrimeAnalogyPacket,
    ProvenanceTag,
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

    def register_profile(self, profile: RequirementProfile) -> None:
        self._profiles[profile.profile_id] = profile

    def get_profile(self, profile_id: str) -> RequirementProfile:
        return self._profiles[profile_id]

    def list_profiles(self) -> Tuple[RequirementProfile, ...]:
        return tuple(self._profiles.values())

    def seed_read_only_cache(self, entries: Sequence[ReadOnlyMemoryEntry]) -> None:
        for entry in entries:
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
