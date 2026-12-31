"""
schemas.py — Canonical Wire Schemas for Conceptual Prime Cross-Domain Analogy Bus (prime_bus)
===============================================================================================
Implements all dataclasses, enums, canonical SHA-256 schema_hash computation, and
JSON round-trip serialization helpers specified in docs/architecture/02_PRIME_ANALOGY_BUS_SPEC.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Literal, Optional, Tuple, Type

from pbi_kernel.curry_howard import ConservationClass, TransportStatus


class BusEndpoint(str, Enum):
    OPENGI = "OPENGI"
    OPENDI = "OPENDI"
    OPENCI = "OPENCI"
    OPENDC = "OPENDC"


class MessageKind(str, Enum):
    ANALOGY_TRANSPORT_REQ = "ANALOGY_TRANSPORT_REQ"
    ANALOGY_TRANSPORT_RESP = "ANALOGY_TRANSPORT_RESP"
    L3_SNAPSHOT_READ_REQ = "L3_SNAPSHOT_READ_REQ"
    L3_SNAPSHOT_READ_RESP = "L3_SNAPSHOT_READ_RESP"
    PRIME_EVOLUTION_DELTA = "PRIME_EVOLUTION_DELTA"

    TWO_SPEED_CONFIRM_REQ = "TWO_SPEED_CONFIRM_REQ"
    TWO_SPEED_CONFIRM_RESP = "TWO_SPEED_CONFIRM_RESP"
    ESCALATION_SYNTH_REQ = "ESCALATION_SYNTH_REQ"
    ESCALATION_SYNTH_RESP = "ESCALATION_SYNTH_RESP"

    L4_FRICTION_EVENT = "L4_FRICTION_EVENT"
    CURATED_UPDATE_PUSH = "CURATED_UPDATE_PUSH"
    L4_TO_L3_PROPOSAL = "L4_TO_L3_PROPOSAL"

    HF_MASK_REQ = "HF_MASK_REQ"
    HF_MASK_RESP = "HF_MASK_RESP"
    HUMAN_SIGNOFF_REQ = "HUMAN_SIGNOFF_REQ"
    HUMAN_SIGNOFF_CERT = "HUMAN_SIGNOFF_CERT"
    MISSING_INFO_QUERY = "MISSING_INFO_QUERY"
    ORACLE_VERIFICATION_RESP = "ORACLE_VERIFICATION_RESP"


class ProvenanceTag(str, Enum):
    EXOGENOUS_REALITY_OUTCOME = "EXOGENOUS_REALITY_OUTCOME"
    TOOL_MEASUREMENT = "TOOL_MEASUREMENT"
    USER_CLAIM = "USER_CLAIM"
    AI_GENERATED = "AI_GENERATED"


@dataclass(frozen=True)
class MCEGatewayMetrics:
    mass_m: float
    complexity_c: float
    entropy_def_omega: float
    caki_snapshot: float


@dataclass(frozen=True)
class RoleMeasurementTelemetry:
    """Optional four-model Prime role & Mercy-Time-Power Bridge telemetry carried over prime_bus."""

    model_role: Literal["OPENGI", "OPENDI", "OPENCI", "OPENDC"]
    primary_metric_name: str
    primary_metric_value: float
    secondary_metric_name: Optional[str] = None
    secondary_metric_value: Optional[float] = None
    epoch_id: int = 0
    source_epoch_t: Optional[int] = None
    observed_epoch_t_plus_dt: Optional[int] = None
    requested_epsilon_res: Optional[float] = None
    delta_bridge_surplus: Optional[float] = None
    action_justified: Optional[bool] = None
    recommended_action: str = ""
    peace_op: Optional[float] = None
    cognitive_drift_delta: Optional[float] = None
    delta_ok_living: Optional[float] = None
    mode: str = "active"


@dataclass(frozen=True)
class PrimeAnalogyPacket:
    packet_id: str
    kind: MessageKind
    source: BusEndpoint
    target: BusEndpoint
    epoch_id: int
    universe_level: int
    domain_id: str
    prime_profile: Tuple[float, float, float, float, float]
    conservation_class: ConservationClass
    constraints_present: Tuple[str, ...]
    reg_residuals: Tuple[str, ...]
    step_budget: int
    min_delta_t: float
    W_D_diag: Tuple[float, float, float, float, float]
    W_D_full: Optional[Tuple[Tuple[float, ...], ...]]
    k_D: float
    D_H: float
    epsilon: float
    transport_status: TransportStatus
    mce_gateway: MCEGatewayMetrics
    proof_ref_id: Optional[str]
    prime_config_version: str
    schema_hash: str = ""

    def __post_init__(self) -> None:
        if not self.schema_hash:
            object.__setattr__(self, "schema_hash", self.compute_schema_hash())

    def compute_schema_hash(self) -> str:
        """Compute deterministic SHA-256 over canonical typed fields (excluding schema_hash itself)."""
        canonical = {
            "epoch_id": int(self.epoch_id),
            "universe_level": int(self.universe_level),
            "domain_id": self.domain_id,
            "prime_profile": [round(float(x), 8) for x in self.prime_profile],
            "conservation_class": self.conservation_class.value,
            "constraints_present": sorted(self.constraints_present),
            "reg_residuals": sorted(self.reg_residuals),
            "step_budget": int(self.step_budget),
            "min_delta_t": float(self.min_delta_t),
            "W_D_diag": [round(float(x), 8) for x in self.W_D_diag],
            "k_D": round(float(self.k_D), 8),
            "epsilon": round(float(self.epsilon), 8),
            "transport_status": self.transport_status.value,
            "proof_ref_id": self.proof_ref_id,
            "prime_config_version": self.prime_config_version,
        }
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class TwoSpeedConfirmRequest:
    request_id: str
    query_text: str
    active_operators: Tuple[str, ...]
    candidate_mce_id: str
    candidate_layer: int
    candidate_epoch_id: int
    candidate_schema_hash: str
    analogy_packet: PrimeAnalogyPacket
    requirement_profile_id: str


@dataclass(frozen=True)
class TwoSpeedConfirmResponse:
    request_id: str
    confirmed: bool
    speed_path: Literal["FAST_PATH_EXACT", "DEEP_ESCALATED", "ABSTAINED_REQUIRES_OPENDC"]
    confirm_latency_ms: float
    resolved_tier: Literal["TIER1_STRICT", "TIER2_GRADED", "TIER3_BOUNDARY_ONLY"]
    caki_verified: float
    reg_residuals: Tuple[str, ...]
    human_signoff_cert_id: Optional[str] = None
    escalation_reason: str = ""


@dataclass(frozen=True)
class L4FrictionEvent:
    event_id: str
    timestamp_utc: str
    session_id: str
    requirement_profile_id: str
    query_text: str
    active_operators: Tuple[str, ...]
    observed_outcome: str
    provenance: ProvenanceTag
    synthetic_lineage_id: Optional[str]
    measured_def_omega: float
    chi_contra_signal: float
    attributed_pattern_id: Optional[str] = None
    branch_id: Optional[str] = None
    domain_id: Optional[str] = None
    record_as_turn: bool = False
    auto_promote_l4: bool = False
    auto_evolve_opengi: bool = False
    await_background_judge: bool = True
    human_signoff_present: Optional[bool] = None
    l3_reference_caki: Optional[float] = None
    reference_anchors: Tuple[str, ...] = ()
    candidate_packet: Optional[PrimeAnalogyPacket] = None
    target_l3_packet: Optional[PrimeAnalogyPacket] = None
    role_telemetry: Optional[RoleMeasurementTelemetry] = None


@dataclass(frozen=True)
class ConsilienceJudgeVerdict:
    """Pickle-/JSON-safe Consilience Judge verdict carried across prime_bus."""

    chi_contra: float
    order_score: float
    knowledge_score: float
    answer_operator: str
    resolves_prior_contradiction: bool = False
    judge_backend: str = "unknown"
    is_live_model: bool = False
    worker_pid: int = 0
    rationale: str = ""


@dataclass(frozen=True)
class CuratedTurnPush:
    """Judged OpenDC -> OpenDI curated turn push driving L4 testing and optional L4->L3 crystallization."""

    push_cert_id: str
    event: L4FrictionEvent
    branch_id: str
    domain_id: str
    judge_verdict: ConsilienceJudgeVerdict
    record_as_turn: bool = True
    quarantined: bool = False
    auto_promote_l4: bool = False
    auto_evolve_opengi: bool = False
    human_signoff_present: Optional[bool] = None
    l3_reference_caki: Optional[float] = None
    candidate_packet: Optional[PrimeAnalogyPacket] = None
    target_l3_packet: Optional[PrimeAnalogyPacket] = None
    role_telemetry: Optional[RoleMeasurementTelemetry] = None


@dataclass(frozen=True)
class PeriodicGrammarConstraint:
    """Domain-agnostic periodic piece grammar state machine serialized across prime_bus."""

    token_pieces: Tuple[Tuple[int, str], ...]
    period: int
    initial_tail: str = ""
    forbidden_frames: Tuple[str, ...] = ()
    max_units: int = 120


@dataclass(frozen=True)
class HFMaskRequest:
    request_id: str
    model_profile: str
    prompt_redacted: str
    query_text: str
    active_operators: Tuple[str, ...]
    target_packet: PrimeAnalogyPacket
    max_new_tokens: int
    grammar_allowed_tokens: Optional[Tuple[int, ...]]
    semantic_target_tokens: Optional[Tuple[int, ...]]
    safety_c_inf_threshold: float
    require_human_signoff_if_tier3: bool = True
    periodic_grammar: Optional[PeriodicGrammarConstraint] = None
    grammar_max_steps: Optional[int] = None


@dataclass(frozen=True)
class MaskedInferenceResult:
    request_id: str
    abstained: bool
    abstention_reason: str
    generated_text: str
    token_ids: Tuple[int, ...]
    pgsa_classification: Literal["SAFE", "MARGINAL", "UNSAFE"]
    diept_marker: str
    theta_agent: float
    theta_target: float
    phase3_skipped: bool
    mean_active_tokens: float
    valence_proxy_e_breve: float
    human_signoff_cert_id: Optional[str] = None
    is_phenomenal_qualia: bool = False
    reg_residuals: Tuple[str, ...] = ()
    transport_status: str = ""
    role_telemetry: Optional[RoleMeasurementTelemetry] = None


@dataclass(frozen=True)
class HumanSignOffRequest:
    signoff_req_id: str
    requester: BusEndpoint
    reason_kind: Literal["TIER3_SOVEREIGNTY", "L4_TO_L3_CRYSTALLIZATION", "OPENGI_CONFLICT_EVOLUTION"]
    summary: str
    payload_digest_sha256: str
    l4_caki: Optional[float] = None
    l3_ref_caki: Optional[float] = None
    reg_residuals: Tuple[str, ...] = ()


@dataclass(frozen=True)
class HumanSignOffCertificate:
    cert_id: str
    signoff_req_id: str
    approved: bool
    approver_identity: str
    signed_payload_digest: str
    issued_at_utc: str
    is_phenomenal_human_authority: bool = True
    signoff_bypassed_prototype_mode: bool = False
    notes: str = ""


@dataclass(frozen=True)
class PrimeConfigEvolutionDelta:
    evolution_id: str
    from_version: str
    to_version: str
    source_l3_epoch_id: int
    domain_id: str
    new_packet: PrimeAnalogyPacket
    chi_contra: float
    p19_conflict_detected: bool
    touches_tier3_boundary: bool
    requires_opendc_signoff: bool
    role_telemetry: Optional[RoleMeasurementTelemetry] = None


@dataclass(frozen=True)
class MissingInfoQuery:
    query_id: str
    requester: BusEndpoint
    domain_id: str
    missing_predicates: Tuple[str, ...]
    missing_operators: Tuple[str, ...]
    recommended_sources: Tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class OracleVerificationResponse:
    query_id: str
    action: Literal["CONTINUE", "STOP_CORROBORATED", "HALT_MISSING_INFO", "HALT_BUDGET_EXHAUSTED"]
    corroborated_coverage: float
    matched_evidence_ids: Tuple[str, ...]
    missing_predicates: Tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class L3SnapshotItem:
    """Compact serialized representation of an immutable L2-L3 MCEObject for stratified OpenGI reads."""

    mce_id: str
    layer: int
    domain: str
    epoch_id: int
    mass: float
    complexity: float
    prime_profile: Tuple[float, float, float, float, float]
    def_omega: float
    caki: float
    schema_hash: str
    content: str = ""


@dataclass(frozen=True)
class L3SnapshotRequest:
    """Request dispatched by OpenGI -> OpenDI for stratified immutable L2-L3 snapshot up to epoch t-1."""

    requested_up_to_epoch: int
    requester: BusEndpoint = BusEndpoint.OPENGI


@dataclass(frozen=True)
class L3SnapshotResponse:
    requested_up_to_epoch: int
    current_synthesis_epoch: int
    items: Tuple[L3SnapshotItem, ...]


@dataclass(frozen=True)
class EscalationSynthRequest:
    """Tier-4 escalated synthesis request routed OpenCI -> OpenDC -> OpenDI on miss/residual/Tier-3."""

    request_id: str
    query_text: str
    prompt_text: str
    active_operators: Tuple[str, ...]
    requirement_profile_id: str
    topic_id: str
    target_packet: PrimeAnalogyPacket
    model_profile: str = "default"
    max_new_tokens: int = 16
    safety_c_inf_threshold: float = 0.65
    required_predicates: Tuple[str, ...] = ()
    grammar_allowed_tokens: Optional[Tuple[int, ...]] = None
    periodic_grammar: Optional[PeriodicGrammarConstraint] = None
    grammar_max_steps: Optional[int] = None
    semantic_target_tokens: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class EscalationSynthResponse:
    """Confirmed Tier-4 escalated synthesis response returned OpenDI -> OpenDC -> OpenCI."""

    request_id: str
    confirmed: bool
    abstained: bool
    abstention_reason: str
    answer_text: str
    resolved_tier: str
    underlying_tier: str
    caki_verified: float
    pgsa_classification: str
    is_phenomenal_qualia: bool = False
    human_signoff_cert_id: Optional[str] = None
    missing_predicates: Tuple[str, ...] = ()
    reg_residuals: Tuple[str, ...] = ()
    generated_text: str = ""
    token_ids: Tuple[int, ...] = ()
    phase3_skipped: bool = False
    mean_active_tokens: float = 0.0


@dataclass(frozen=True)
class BusAuditRecord:
    seq_id: int
    source: BusEndpoint
    target: BusEndpoint
    kind: MessageKind
    allowed: bool
    worker_pid: int
    latency_ms: float
    detail: str = ""


@dataclass(frozen=True)
class BusEnvelope:
    """Uniform routing wrapper inspected by PrimeBusACLValidator across all transports."""

    source: BusEndpoint
    target: BusEndpoint
    kind: MessageKind
    payload: Any
    payload_type: str = ""
    current_synthesis_epoch: int = 1
    envelope_id: str = ""

    def __post_init__(self) -> None:
        if not self.payload_type:
            object.__setattr__(self, "payload_type", type(self.payload).__name__)


_PAYLOAD_REGISTRY: Dict[str, Type[Any]] = {
    "MCEGatewayMetrics": MCEGatewayMetrics,
    "RoleMeasurementTelemetry": RoleMeasurementTelemetry,
    "PrimeAnalogyPacket": PrimeAnalogyPacket,
    "TwoSpeedConfirmRequest": TwoSpeedConfirmRequest,
    "TwoSpeedConfirmResponse": TwoSpeedConfirmResponse,
    "L4FrictionEvent": L4FrictionEvent,
    "ConsilienceJudgeVerdict": ConsilienceJudgeVerdict,
    "CuratedTurnPush": CuratedTurnPush,
    "HFMaskRequest": HFMaskRequest,
    "MaskedInferenceResult": MaskedInferenceResult,
    "PeriodicGrammarConstraint": PeriodicGrammarConstraint,
    "HumanSignOffRequest": HumanSignOffRequest,
    "HumanSignOffCertificate": HumanSignOffCertificate,
    "PrimeConfigEvolutionDelta": PrimeConfigEvolutionDelta,
    "MissingInfoQuery": MissingInfoQuery,
    "OracleVerificationResponse": OracleVerificationResponse,
    "L3SnapshotItem": L3SnapshotItem,
    "L3SnapshotRequest": L3SnapshotRequest,
    "L3SnapshotResponse": L3SnapshotResponse,
    "EscalationSynthRequest": EscalationSynthRequest,
    "EscalationSynthResponse": EscalationSynthResponse,
    "dict": dict,
}


def _json_encode_obj(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        d = asdict(obj)
        for k, v in list(d.items()):
            d[k] = _json_encode_obj(v)
        return d
    if isinstance(obj, tuple):
        return [_json_encode_obj(x) for x in obj]
    if isinstance(obj, list):
        return [_json_encode_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_encode_obj(v) for k, v in obj.items()}
    return obj


def _reconstruct_payload(type_name: str, data: Any) -> Any:
    if type_name == "dict" or data is None or not isinstance(data, dict):
        return data
    if type_name == "RoleMeasurementTelemetry":
        return RoleMeasurementTelemetry(
            model_role=data["model_role"],
            primary_metric_name=str(data["primary_metric_name"]),
            primary_metric_value=float(data["primary_metric_value"]),
            secondary_metric_name=data.get("secondary_metric_name"),
            secondary_metric_value=(
                float(data["secondary_metric_value"])
                if data.get("secondary_metric_value") is not None
                else None
            ),
            epoch_id=int(data.get("epoch_id", 0)),
            source_epoch_t=(
                int(data["source_epoch_t"]) if data.get("source_epoch_t") is not None else None
            ),
            observed_epoch_t_plus_dt=(
                int(data["observed_epoch_t_plus_dt"])
                if data.get("observed_epoch_t_plus_dt") is not None
                else None
            ),
            requested_epsilon_res=(
                float(data["requested_epsilon_res"])
                if data.get("requested_epsilon_res") is not None
                else None
            ),
            delta_bridge_surplus=(
                float(data["delta_bridge_surplus"])
                if data.get("delta_bridge_surplus") is not None
                else None
            ),
            action_justified=data.get("action_justified"),
            recommended_action=str(data.get("recommended_action", "")),
            peace_op=(float(data["peace_op"]) if data.get("peace_op") is not None else None),
            cognitive_drift_delta=(
                float(data["cognitive_drift_delta"])
                if data.get("cognitive_drift_delta") is not None
                else None
            ),
            delta_ok_living=(
                float(data["delta_ok_living"])
                if data.get("delta_ok_living") is not None
                else None
            ),
            mode=str(data.get("mode", "active")),
        )
    if type_name == "PrimeAnalogyPacket":
        return PrimeAnalogyPacket(
            packet_id=data["packet_id"],
            kind=MessageKind(data["kind"]),
            source=BusEndpoint(data["source"]),
            target=BusEndpoint(data["target"]),
            epoch_id=int(data["epoch_id"]),
            universe_level=int(data["universe_level"]),
            domain_id=data["domain_id"],
            prime_profile=tuple(float(x) for x in data["prime_profile"]),  # type: ignore[arg-type]
            conservation_class=ConservationClass(data["conservation_class"]),
            constraints_present=tuple(data["constraints_present"]),
            reg_residuals=tuple(data["reg_residuals"]),
            step_budget=int(data["step_budget"]),
            min_delta_t=float(data["min_delta_t"]),
            W_D_diag=tuple(float(x) for x in data["W_D_diag"]),  # type: ignore[arg-type]
            W_D_full=(
                tuple(tuple(float(y) for y in row) for row in data["W_D_full"])
                if data.get("W_D_full") is not None
                else None
            ),
            k_D=float(data["k_D"]),
            D_H=float(data["D_H"]),
            epsilon=float(data["epsilon"]),
            transport_status=TransportStatus(data["transport_status"]),
            mce_gateway=MCEGatewayMetrics(**data["mce_gateway"]),
            proof_ref_id=data.get("proof_ref_id"),
            prime_config_version=data["prime_config_version"],
            schema_hash=data.get("schema_hash", ""),
        )
    if type_name == "TwoSpeedConfirmRequest":
        return TwoSpeedConfirmRequest(
            request_id=data["request_id"],
            query_text=data["query_text"],
            active_operators=tuple(data["active_operators"]),
            candidate_mce_id=data["candidate_mce_id"],
            candidate_layer=int(data["candidate_layer"]),
            candidate_epoch_id=int(data["candidate_epoch_id"]),
            candidate_schema_hash=data["candidate_schema_hash"],
            analogy_packet=_reconstruct_payload("PrimeAnalogyPacket", data["analogy_packet"]),
            requirement_profile_id=data["requirement_profile_id"],
        )
    if type_name == "TwoSpeedConfirmResponse":
        return TwoSpeedConfirmResponse(
            request_id=data["request_id"],
            confirmed=bool(data["confirmed"]),
            speed_path=data["speed_path"],
            confirm_latency_ms=float(data["confirm_latency_ms"]),
            resolved_tier=data["resolved_tier"],
            caki_verified=float(data["caki_verified"]),
            reg_residuals=tuple(data["reg_residuals"]),
            human_signoff_cert_id=data.get("human_signoff_cert_id"),
            escalation_reason=data.get("escalation_reason", ""),
        )
    if type_name == "L4FrictionEvent":
        return L4FrictionEvent(
            event_id=data["event_id"],
            timestamp_utc=data["timestamp_utc"],
            session_id=data["session_id"],
            requirement_profile_id=data["requirement_profile_id"],
            query_text=data["query_text"],
            active_operators=tuple(data["active_operators"]),
            observed_outcome=data["observed_outcome"],
            provenance=ProvenanceTag(data["provenance"]),
            synthetic_lineage_id=data.get("synthetic_lineage_id"),
            measured_def_omega=float(data["measured_def_omega"]),
            chi_contra_signal=float(data["chi_contra_signal"]),
            attributed_pattern_id=data.get("attributed_pattern_id"),
            branch_id=data.get("branch_id"),
            domain_id=data.get("domain_id"),
            record_as_turn=bool(data.get("record_as_turn", False)),
            auto_promote_l4=bool(data.get("auto_promote_l4", False)),
            auto_evolve_opengi=bool(data.get("auto_evolve_opengi", False)),
            await_background_judge=bool(data.get("await_background_judge", True)),
            human_signoff_present=data.get("human_signoff_present"),
            l3_reference_caki=(
                float(data["l3_reference_caki"]) if data.get("l3_reference_caki") is not None else None
            ),
            reference_anchors=tuple(str(x) for x in data.get("reference_anchors", ())),
            candidate_packet=(
                _reconstruct_payload("PrimeAnalogyPacket", data["candidate_packet"])
                if data.get("candidate_packet") is not None
                else None
            ),
            target_l3_packet=(
                _reconstruct_payload("PrimeAnalogyPacket", data["target_l3_packet"])
                if data.get("target_l3_packet") is not None
                else None
            ),
            role_telemetry=(
                _reconstruct_payload("RoleMeasurementTelemetry", data["role_telemetry"])
                if data.get("role_telemetry") is not None
                else None
            ),
        )
    if type_name == "ConsilienceJudgeVerdict":
        return ConsilienceJudgeVerdict(
            chi_contra=float(data["chi_contra"]),
            order_score=float(data["order_score"]),
            knowledge_score=float(data["knowledge_score"]),
            answer_operator=str(data["answer_operator"]),
            resolves_prior_contradiction=bool(data.get("resolves_prior_contradiction", False)),
            judge_backend=str(data.get("judge_backend", "unknown")),
            is_live_model=bool(data.get("is_live_model", False)),
            worker_pid=int(data.get("worker_pid", 0)),
            rationale=str(data.get("rationale", "")),
        )
    if type_name == "CuratedTurnPush":
        return CuratedTurnPush(
            push_cert_id=data["push_cert_id"],
            event=_reconstruct_payload("L4FrictionEvent", data["event"]),
            branch_id=data["branch_id"],
            domain_id=data["domain_id"],
            judge_verdict=_reconstruct_payload("ConsilienceJudgeVerdict", data["judge_verdict"]),
            record_as_turn=bool(data.get("record_as_turn", True)),
            quarantined=bool(data.get("quarantined", False)),
            auto_promote_l4=bool(data.get("auto_promote_l4", False)),
            auto_evolve_opengi=bool(data.get("auto_evolve_opengi", False)),
            human_signoff_present=data.get("human_signoff_present"),
            l3_reference_caki=(
                float(data["l3_reference_caki"]) if data.get("l3_reference_caki") is not None else None
            ),
            candidate_packet=(
                _reconstruct_payload("PrimeAnalogyPacket", data["candidate_packet"])
                if data.get("candidate_packet") is not None
                else None
            ),
            target_l3_packet=(
                _reconstruct_payload("PrimeAnalogyPacket", data["target_l3_packet"])
                if data.get("target_l3_packet") is not None
                else None
            ),
            role_telemetry=(
                _reconstruct_payload("RoleMeasurementTelemetry", data["role_telemetry"])
                if data.get("role_telemetry") is not None
                else None
            ),
        )
    if type_name == "PeriodicGrammarConstraint":
        return PeriodicGrammarConstraint(
            token_pieces=tuple((int(pair[0]), str(pair[1])) for pair in data["token_pieces"]),
            period=int(data["period"]),
            initial_tail=str(data.get("initial_tail", "")),
            forbidden_frames=tuple(str(x) for x in data.get("forbidden_frames", ())),
            max_units=int(data.get("max_units", 120)),
        )
    if type_name == "HFMaskRequest":
        return HFMaskRequest(
            request_id=data["request_id"],
            model_profile=data["model_profile"],
            prompt_redacted=data["prompt_redacted"],
            query_text=data["query_text"],
            active_operators=tuple(data["active_operators"]),
            target_packet=_reconstruct_payload("PrimeAnalogyPacket", data["target_packet"]),
            max_new_tokens=int(data["max_new_tokens"]),
            grammar_allowed_tokens=(
                tuple(int(x) for x in data["grammar_allowed_tokens"])
                if data.get("grammar_allowed_tokens") is not None
                else None
            ),
            semantic_target_tokens=(
                tuple(int(x) for x in data["semantic_target_tokens"])
                if data.get("semantic_target_tokens") is not None
                else None
            ),
            safety_c_inf_threshold=float(data["safety_c_inf_threshold"]),
            require_human_signoff_if_tier3=bool(data.get("require_human_signoff_if_tier3", True)),
            periodic_grammar=(
                _reconstruct_payload("PeriodicGrammarConstraint", data["periodic_grammar"])
                if data.get("periodic_grammar") is not None
                else None
            ),
            grammar_max_steps=(
                int(data["grammar_max_steps"]) if data.get("grammar_max_steps") is not None else None
            ),
        )
    if type_name == "MaskedInferenceResult":
        return MaskedInferenceResult(
            request_id=data["request_id"],
            abstained=bool(data["abstained"]),
            abstention_reason=data["abstention_reason"],
            generated_text=data["generated_text"],
            token_ids=tuple(int(x) for x in data["token_ids"]),
            pgsa_classification=data["pgsa_classification"],
            diept_marker=data["diept_marker"],
            theta_agent=float(data["theta_agent"]),
            theta_target=float(data["theta_target"]),
            phase3_skipped=bool(data["phase3_skipped"]),
            mean_active_tokens=float(data["mean_active_tokens"]),
            valence_proxy_e_breve=float(data["valence_proxy_e_breve"]),
            human_signoff_cert_id=data.get("human_signoff_cert_id"),
            is_phenomenal_qualia=bool(data.get("is_phenomenal_qualia", False)),
            reg_residuals=tuple(data.get("reg_residuals", ())),
            transport_status=str(data.get("transport_status", "")),
            role_telemetry=(
                _reconstruct_payload("RoleMeasurementTelemetry", data["role_telemetry"])
                if data.get("role_telemetry") is not None
                else None
            ),
        )
    if type_name == "HumanSignOffRequest":
        return HumanSignOffRequest(
            signoff_req_id=data["signoff_req_id"],
            requester=BusEndpoint(data["requester"]),
            reason_kind=data["reason_kind"],
            summary=data["summary"],
            payload_digest_sha256=data["payload_digest_sha256"],
            l4_caki=data.get("l4_caki"),
            l3_ref_caki=data.get("l3_ref_caki"),
            reg_residuals=tuple(data.get("reg_residuals", ())),
        )
    if type_name == "HumanSignOffCertificate":
        return HumanSignOffCertificate(**data)
    if type_name == "PrimeConfigEvolutionDelta":
        return PrimeConfigEvolutionDelta(
            evolution_id=data["evolution_id"],
            from_version=data["from_version"],
            to_version=data["to_version"],
            source_l3_epoch_id=int(data["source_l3_epoch_id"]),
            domain_id=data["domain_id"],
            new_packet=_reconstruct_payload("PrimeAnalogyPacket", data["new_packet"]),
            chi_contra=float(data["chi_contra"]),
            p19_conflict_detected=bool(data["p19_conflict_detected"]),
            touches_tier3_boundary=bool(data["touches_tier3_boundary"]),
            requires_opendc_signoff=bool(data["requires_opendc_signoff"]),
            role_telemetry=(
                _reconstruct_payload("RoleMeasurementTelemetry", data["role_telemetry"])
                if data.get("role_telemetry") is not None
                else None
            ),
        )
    if type_name == "MissingInfoQuery":
        return MissingInfoQuery(
            query_id=data["query_id"],
            requester=BusEndpoint(data["requester"]),
            domain_id=data["domain_id"],
            missing_predicates=tuple(data["missing_predicates"]),
            missing_operators=tuple(data["missing_operators"]),
            recommended_sources=tuple(data["recommended_sources"]),
            reason=data["reason"],
        )
    if type_name == "OracleVerificationResponse":
        return OracleVerificationResponse(
            query_id=data["query_id"],
            action=data["action"],
            corroborated_coverage=float(data["corroborated_coverage"]),
            matched_evidence_ids=tuple(data["matched_evidence_ids"]),
            missing_predicates=tuple(data["missing_predicates"]),
            rationale=data["rationale"],
        )
    if type_name == "L3SnapshotItem":
        return L3SnapshotItem(
            mce_id=data["mce_id"],
            layer=int(data["layer"]),
            domain=data["domain"],
            epoch_id=int(data["epoch_id"]),
            mass=float(data["mass"]),
            complexity=float(data["complexity"]),
            prime_profile=tuple(float(x) for x in data["prime_profile"]),  # type: ignore[arg-type]
            def_omega=float(data["def_omega"]),
            caki=float(data["caki"]),
            schema_hash=data["schema_hash"],
            content=data.get("content", ""),
        )
    if type_name == "L3SnapshotRequest":
        return L3SnapshotRequest(
            requested_up_to_epoch=int(data["requested_up_to_epoch"]),
            requester=BusEndpoint(data.get("requester", "OPENGI")),
        )
    if type_name == "L3SnapshotResponse":
        return L3SnapshotResponse(
            requested_up_to_epoch=int(data["requested_up_to_epoch"]),
            current_synthesis_epoch=int(data["current_synthesis_epoch"]),
            items=tuple(_reconstruct_payload("L3SnapshotItem", it) for it in data["items"]),
        )
    if type_name == "EscalationSynthRequest":
        return EscalationSynthRequest(
            request_id=data["request_id"],
            query_text=data["query_text"],
            prompt_text=data["prompt_text"],
            active_operators=tuple(data["active_operators"]),
            requirement_profile_id=data["requirement_profile_id"],
            topic_id=data["topic_id"],
            target_packet=_reconstruct_payload("PrimeAnalogyPacket", data["target_packet"]),
            model_profile=data.get("model_profile", "default"),
            max_new_tokens=int(data.get("max_new_tokens", 16)),
            safety_c_inf_threshold=float(data.get("safety_c_inf_threshold", 0.65)),
            required_predicates=tuple(data.get("required_predicates", ())),
            grammar_allowed_tokens=(
                tuple(int(x) for x in data["grammar_allowed_tokens"])
                if data.get("grammar_allowed_tokens") is not None
                else None
            ),
            periodic_grammar=(
                _reconstruct_payload("PeriodicGrammarConstraint", data["periodic_grammar"])
                if data.get("periodic_grammar") is not None
                else None
            ),
            grammar_max_steps=(
                int(data["grammar_max_steps"]) if data.get("grammar_max_steps") is not None else None
            ),
            semantic_target_tokens=(
                tuple(int(x) for x in data["semantic_target_tokens"])
                if data.get("semantic_target_tokens") is not None
                else None
            ),
        )
    if type_name == "EscalationSynthResponse":
        return EscalationSynthResponse(
            request_id=data["request_id"],
            confirmed=bool(data["confirmed"]),
            abstained=bool(data["abstained"]),
            abstention_reason=data["abstention_reason"],
            answer_text=data["answer_text"],
            resolved_tier=data["resolved_tier"],
            underlying_tier=data["underlying_tier"],
            caki_verified=float(data["caki_verified"]),
            pgsa_classification=data["pgsa_classification"],
            is_phenomenal_qualia=bool(data.get("is_phenomenal_qualia", False)),
            human_signoff_cert_id=data.get("human_signoff_cert_id"),
            missing_predicates=tuple(data.get("missing_predicates", ())),
            reg_residuals=tuple(data.get("reg_residuals", ())),
            generated_text=str(data.get("generated_text", "")),
            token_ids=tuple(int(x) for x in data.get("token_ids", ())),
            phase3_skipped=bool(data.get("phase3_skipped", False)),
            mean_active_tokens=float(data.get("mean_active_tokens", 0.0)),
        )
    return data


def serialize_envelope(envelope: BusEnvelope) -> bytes:
    """Serialize BusEnvelope into compact canonical JSON bytes."""
    wire = {
        "source": envelope.source.value,
        "target": envelope.target.value,
        "kind": envelope.kind.value,
        "payload_type": envelope.payload_type,
        "payload": _json_encode_obj(envelope.payload),
        "current_synthesis_epoch": int(envelope.current_synthesis_epoch),
        "envelope_id": envelope.envelope_id,
    }
    return json.dumps(wire, separators=(",", ":"), sort_keys=True).encode("utf-8")


def deserialize_envelope(raw: bytes) -> BusEnvelope:
    """Deserialize JSON wire bytes back into typed BusEnvelope."""
    doc = json.loads(raw.decode("utf-8"))
    p_type = doc.get("payload_type", "dict")
    payload = _reconstruct_payload(p_type, doc.get("payload"))
    return BusEnvelope(
        source=BusEndpoint(doc["source"]),
        target=BusEndpoint(doc["target"]),
        kind=MessageKind(doc["kind"]),
        payload=payload,
        payload_type=p_type,
        current_synthesis_epoch=int(doc.get("current_synthesis_epoch", 1)),
        envelope_id=doc.get("envelope_id", ""),
    )


def serialize_packet_compact(packet: PrimeAnalogyPacket) -> bytes:
    """Serialize a standalone PrimeAnalogyPacket into compact JSON bytes (without BusEnvelope wrapper)."""
    return json.dumps(_json_encode_obj(packet), separators=(",", ":"), sort_keys=True).encode("utf-8")
