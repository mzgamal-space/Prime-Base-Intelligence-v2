"""
acl.py — Hard Transport-Level Air-Gap ACL, Stratification & Wire Validator
==========================================================================
Enforces the architectural invariants identically across InProcessBus,
MultiprocessIPCBus, and HTTPJSONBus BEFORE delivery:
  1. Hard Air-Gap Firewall: OpenCI can NEVER write or mutate OpenDI or OpenGI.
  2. Stratified OpenDI -> OpenGI Read Law: L3_SNAPSHOT_READ_RESP may only carry
     immutable L2-L3 items with epoch_id < current_synthesis_epoch.
  3. Theorem 7B Filter: CURATED_UPDATE_PUSH blocks AI_GENERATED or synthetic lineage loops.
  4. PrimeAnalogyPacket O/J/K/M/P wire invariants.
  5. OpenGI autonomous evolution guard: P-19 conflicts or Tier-3 impacts must route to OpenDC.
"""

from __future__ import annotations

import math
from typing import Any, Dict, FrozenSet, Tuple

from pbi_kernel.curry_howard import MAX_FINITE_STEP_BUDGET
from pbi_kernel.mce import KnowledgeLayer
from prime_bus.errors import BusAirGapViolationError, BusStratificationError, BusValidationError
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    CuratedTurnPush,
    L3SnapshotResponse,
    L4FrictionEvent,
    MessageKind,
    PrimeAnalogyPacket,
    PrimeConfigEvolutionDelta,
    ProvenanceTag,
    TwoSpeedConfirmRequest,
)

ALLOWED_ROUTES: Dict[Tuple[BusEndpoint, BusEndpoint], FrozenSet[MessageKind]] = {
    # OpenCI -> OpenDI: read-only two-speed confirmation ONLY (zero writes/mutations)
    (BusEndpoint.OPENCI, BusEndpoint.OPENDI): frozenset(
        {
            MessageKind.TWO_SPEED_CONFIRM_REQ,
        }
    ),
    # OpenCI -> OpenGI: NO direct write/evolution/query routes permitted
    (BusEndpoint.OPENCI, BusEndpoint.OPENGI): frozenset(),
    # OpenCI -> OpenDC: friction events and escalation requests ONLY
    (BusEndpoint.OPENCI, BusEndpoint.OPENDC): frozenset(
        {
            MessageKind.L4_FRICTION_EVENT,
            MessageKind.ESCALATION_SYNTH_REQ,
        }
    ),
    # OpenDC -> OpenCI: confirmed escalation responses
    (BusEndpoint.OPENDC, BusEndpoint.OPENCI): frozenset(
        {
            MessageKind.ESCALATION_SYNTH_RESP,
        }
    ),
    # OpenDC -> OpenDI: curated exogenous updates, masked HF responses, sign-off certs, oracle verdicts, read-only L3 snapshots
    (BusEndpoint.OPENDC, BusEndpoint.OPENDI): frozenset(
        {
            MessageKind.CURATED_UPDATE_PUSH,
            MessageKind.HF_MASK_RESP,
            MessageKind.HUMAN_SIGNOFF_CERT,
            MessageKind.ORACLE_VERIFICATION_RESP,
            MessageKind.ESCALATION_SYNTH_REQ,
            MessageKind.L3_SNAPSHOT_READ_REQ,
        }
    ),
    # OpenDI -> OpenDC: HF mask calls, sign-off requests, L4->L3 proposals, escalation responses, missing info
    (BusEndpoint.OPENDI, BusEndpoint.OPENDC): frozenset(
        {
            MessageKind.HF_MASK_REQ,
            MessageKind.HUMAN_SIGNOFF_REQ,
            MessageKind.L4_TO_L3_PROPOSAL,
            MessageKind.ESCALATION_SYNTH_RESP,
            MessageKind.MISSING_INFO_QUERY,
        }
    ),
    # OpenDI -> OpenCI: two-speed confirmation responses ONLY
    (BusEndpoint.OPENDI, BusEndpoint.OPENCI): frozenset(
        {
            MessageKind.TWO_SPEED_CONFIRM_RESP,
        }
    ),
    # OpenDI -> OpenGI: analogy transport requests, stratified L2-L3 snapshots, oracle responses
    (BusEndpoint.OPENDI, BusEndpoint.OPENGI): frozenset(
        {
            MessageKind.ANALOGY_TRANSPORT_REQ,
            MessageKind.L3_SNAPSHOT_READ_RESP,
            MessageKind.ORACLE_VERIFICATION_RESP,
        }
    ),
    # OpenGI -> OpenDI: analogy transport responses, snapshot requests, non-conflicting Prime evolutions
    (BusEndpoint.OPENGI, BusEndpoint.OPENDI): frozenset(
        {
            MessageKind.ANALOGY_TRANSPORT_RESP,
            MessageKind.L3_SNAPSHOT_READ_REQ,
            MessageKind.PRIME_EVOLUTION_DELTA,
            MessageKind.MISSING_INFO_QUERY,
        }
    ),
    # OpenGI -> OpenDC: conflict/Tier-3 sign-off requests, evolution audit, missing info
    (BusEndpoint.OPENGI, BusEndpoint.OPENDC): frozenset(
        {
            MessageKind.HUMAN_SIGNOFF_REQ,
            MessageKind.PRIME_EVOLUTION_DELTA,
            MessageKind.MISSING_INFO_QUERY,
        }
    ),
    # OpenDC -> OpenGI: sign-off certs & oracle responses
    (BusEndpoint.OPENDC, BusEndpoint.OPENGI): frozenset(
        {
            MessageKind.HUMAN_SIGNOFF_CERT,
            MessageKind.ORACLE_VERIFICATION_RESP,
        }
    ),
}


def validate_prime_analogy_packet(packet: PrimeAnalogyPacket) -> None:
    """Validate O/J/K/M/P wire invariants on a PrimeAnalogyPacket."""
    if len(packet.prime_profile) != 5:
        raise BusValidationError(f"O/K violation: prime_profile must have length 5, got {len(packet.prime_profile)}.")
    if any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in packet.prime_profile):
        raise BusValidationError(f"O violation: prime_profile entries must be finite in [0, 1]; got {packet.prime_profile}.")
    if abs(sum(packet.prime_profile) - 1.0) > 1e-6:
        raise BusValidationError(f"O violation: prime_profile must sum to 1.0; got {sum(packet.prime_profile):.8f}.")

    if packet.universe_level < 0:
        raise BusValidationError(f"O violation: universe_level must be >= 0; got {packet.universe_level}.")
    if packet.epoch_id < 0:
        raise BusValidationError(f"O violation: epoch_id must be >= 0; got {packet.epoch_id}.")

    if (
        isinstance(packet.step_budget, bool)
        or not isinstance(packet.step_budget, int)
        or packet.step_budget <= 0
        or packet.step_budget >= MAX_FINITE_STEP_BUDGET
    ):
        raise BusValidationError(
            f"P violation: step_budget={packet.step_budget} must lie in [1, {MAX_FINITE_STEP_BUDGET - 1}]."
        )
    if (not math.isfinite(packet.min_delta_t)) or packet.min_delta_t <= 0.0:
        raise BusValidationError(f"P violation: min_delta_t={packet.min_delta_t} must be > 0 and finite.")

    if len(packet.W_D_diag) != 5 or any((not math.isfinite(w)) or w <= 0.0 for w in packet.W_D_diag):
        raise BusValidationError(f"O/J violation: W_D_diag must contain 5 positive finite entries; got {packet.W_D_diag}.")
    if not (0.0 < packet.k_D < 1.0):
        raise BusValidationError(f"M violation: k_D must lie in (0, 1); got {packet.k_D}.")
    if not (0.0 <= packet.epsilon <= 1.0):
        raise BusValidationError(f"M violation: epsilon must lie in [0, 1]; got {packet.epsilon}.")

    # Justice (J): detect explicit A and ~A polarity contradiction in constraints_present
    seen: Dict[str, bool] = {}
    for raw_pred in packet.constraints_present:
        s = str(raw_pred).strip().lower()
        if not s:
            continue
        pol = not s.startswith("~")
        pred = s[1:] if s.startswith("~") else s
        if pred in seen and seen[pred] != pol:
            raise BusValidationError(f"J contradiction (bottom): predicate '{pred}' appears with both polarities.")
        seen[pred] = pol


class PrimeBusACLValidator:
    """Shared validator invoked identically across all PrimeBusTransport implementations."""

    @staticmethod
    def validate(envelope: BusEnvelope) -> None:
        allowed = ALLOWED_ROUTES.get((envelope.source, envelope.target), frozenset())
        if envelope.kind not in allowed:
            raise BusAirGapViolationError(
                f"Air-Gap / ACL Violation: route {envelope.source.value} -> {envelope.target.value} "
                f"does not permit MessageKind '{envelope.kind.value}'."
            )

        payload: Any = envelope.payload

        if isinstance(payload, PrimeAnalogyPacket):
            validate_prime_analogy_packet(payload)
        elif isinstance(payload, TwoSpeedConfirmRequest):
            validate_prime_analogy_packet(payload.analogy_packet)
        elif isinstance(payload, L4FrictionEvent):
            if payload.candidate_packet is not None:
                validate_prime_analogy_packet(payload.candidate_packet)
            if payload.target_l3_packet is not None:
                validate_prime_analogy_packet(payload.target_l3_packet)
        elif isinstance(payload, CuratedTurnPush):
            if payload.candidate_packet is not None:
                validate_prime_analogy_packet(payload.candidate_packet)
            if payload.target_l3_packet is not None:
                validate_prime_analogy_packet(payload.target_l3_packet)

        # Stratified OpenDI -> OpenGI read guard: immutable L2-L3, epoch < current_synthesis_epoch ONLY
        if envelope.kind == MessageKind.L3_SNAPSHOT_READ_RESP:
            if not isinstance(payload, L3SnapshotResponse):
                raise BusStratificationError("L3_SNAPSHOT_READ_RESP requires L3SnapshotResponse payload.")
            cur_ep = max(int(envelope.current_synthesis_epoch), int(payload.current_synthesis_epoch))
            for item in payload.items:
                if item.layer not in (int(KnowledgeLayer.L2_SCIENTIFIC), int(KnowledgeLayer.L3_CROSS_DOMAIN)):
                    raise BusStratificationError(
                        f"Stratification violation: OpenGI may only read immutable L2-L3 items; got layer={item.layer} ({item.mce_id})."
                    )
                if item.epoch_id >= cur_ep:
                    raise BusStratificationError(
                        f"Stratification violation: snapshot item '{item.mce_id}' epoch={item.epoch_id} "
                        f"is not strictly below current_synthesis_epoch={cur_ep}."
                    )

        # Theorem 7B Anti-Collapse filter on OpenDC -> OpenDI curated updates
        if envelope.kind == MessageKind.CURATED_UPDATE_PUSH:
            ev = payload.event if isinstance(payload, CuratedTurnPush) else payload
            if isinstance(ev, L4FrictionEvent):
                if ev.provenance == ProvenanceTag.AI_GENERATED or ev.synthetic_lineage_id is not None:
                    raise BusValidationError(
                        "Theorem 7B Anti-Collapse violation: AI_GENERATED or synthetic-lineage events "
                        "cannot be pushed to OpenDI via CURATED_UPDATE_PUSH."
                    )

        # OpenGI -> OpenDI evolution guard: conflicts or Tier-3 boundaries must go to OpenDC for sign-off
        if (
            envelope.source == BusEndpoint.OPENGI
            and envelope.target == BusEndpoint.OPENDI
            and envelope.kind == MessageKind.PRIME_EVOLUTION_DELTA
            and isinstance(payload, PrimeConfigEvolutionDelta)
        ):
            validate_prime_analogy_packet(payload.new_packet)
            if payload.p19_conflict_detected or payload.touches_tier3_boundary or payload.chi_contra > 0.0:
                raise BusValidationError(
                    "OpenGI evolution with P-19 conflict, Tier-3 boundary impact, or chi_contra > 0 "
                    "cannot broadcast directly to OpenDI; escalate to OpenDC for sign-off."
                )
