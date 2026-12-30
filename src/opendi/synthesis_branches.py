"""
synthesis_branches.py — Mutable L4 Epistemic Synthesis Branches & 0/11 -> 11/11 Ledger (OpenDI)
==================================================================================================
Tracks topic-scoped L4 synthesis sessions inside OpenDI:
  - Every new topic branch starts strictly at 0/11 fulfilled Q_omega operators
  - Enforces defense-in-depth Theorem 7B rejection on curated update ingestion
  - Synchronizes contractive CAKI (< v_inf = 0.8929) and Def(Omega) across multi-turn synthesis
  - Produces Consilience Standard v1.4 PromotionReadiness diagnostics before L4 -> L3 submission
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.consilience_standard import (
    ConversationConsilienceSession,
    PromotionReadiness,
    TurnConsilienceRecord,
)
from pbi_kernel.primes import PrimeVector
from prime_bus.errors import BusValidationError
from prime_bus.schemas import L4FrictionEvent, ProvenanceTag


@dataclass
class L4SynthesisBranch:
    branch_id: str
    domain: str
    session: ConversationConsilienceSession
    caki: float
    def_omega: float = 0.04
    c_inf: float = 0.15
    prime_vector: PrimeVector = field(default_factory=PrimeVector.ideal)
    curated_events: List[L4FrictionEvent] = field(default_factory=list)
    promoted_l3_id: Optional[str] = None


class L4SynthesisLedger:
    """
    Manages live L4 synthesis branches inside OpenDI without ever mutating immutable L0-L3 stores.
    """

    def __init__(self, l3_caki_floor: float = 0.75) -> None:
        self.l3_caki_floor = float(l3_caki_floor)
        self._branches: Dict[str, L4SynthesisBranch] = {}
        self._lock = threading.RLock()

    def get_or_create_branch(self, branch_id: str, domain: str = "General") -> L4SynthesisBranch:
        with self._lock:
            if branch_id not in self._branches:
                sess = ConversationConsilienceSession(topic_id=branch_id)
                self._branches[branch_id] = L4SynthesisBranch(
                    branch_id=branch_id,
                    domain=domain,
                    session=sess,
                    caki=sess.current_caki,
                )
            return self._branches[branch_id]

    def get_branch(self, branch_id: str) -> Optional[L4SynthesisBranch]:
        with self._lock:
            return self._branches.get(branch_id)

    def ingest_curated_event(
        self,
        branch_id: str,
        event: L4FrictionEvent,
        domain: Optional[str] = None,
        record_as_turn: bool = False,
    ) -> L4SynthesisBranch:
        if event.provenance == ProvenanceTag.AI_GENERATED or event.synthetic_lineage_id is not None:
            raise BusValidationError(
                "Theorem 7B defense-in-depth inside OpenDI: cannot ingest AI_GENERATED or synthetic lineage event."
            )
        with self._lock:
            br = self.get_or_create_branch(
                branch_id=branch_id,
                domain=domain or event.requirement_profile_id or "General",
            )
            br.curated_events.append(event)
            if record_as_turn and event.active_operators:
                grounded = event.provenance in (
                    ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                    ProvenanceTag.TOOL_MEASUREMENT,
                )
                quality = max(0.75, 1.0 - float(event.measured_def_omega))
                self.record_turn(
                    branch_id=branch_id,
                    query=event.query_text,
                    response_text=event.observed_outcome,
                    query_operators=event.active_operators,
                    answer_operator=event.active_operators[0],
                    order_score=quality,
                    knowledge_score=quality,
                    chi_contra=max(0.0, float(event.chi_contra_signal)),
                    external_grounded=grounded,
                    rationale=f"Curated event {event.event_id} ({event.provenance.value})",
                )
            return br

    def record_turn(
        self,
        branch_id: str,
        query: str,
        response_text: str,
        query_operators: Sequence[str],
        answer_operator: str,
        order_score: float,
        knowledge_score: float,
        chi_contra: float = 0.0,
        resolves_prior_contradiction: bool = False,
        external_grounded: bool = True,
        domain: str = "General",
        worker_pid: Optional[int] = None,
        rationale: str = "",
    ) -> TurnConsilienceRecord:
        with self._lock:
            br = self.get_or_create_branch(branch_id=branch_id, domain=domain)
            rec = br.session.record_turn(
                query=query,
                response_text=response_text,
                query_operators=query_operators,
                answer_operator=answer_operator,
                order_score=order_score,
                knowledge_score=knowledge_score,
                chi_contra=chi_contra,
                resolves_prior_contradiction=resolves_prior_contradiction,
                external_grounded=external_grounded,
                worker_pid=worker_pid,
                rationale=rationale,
            )
            ev = br.session.evaluate(scope="full_11_operators")
            br.caki = float(min(DEFAULT_V_INF_8 - 1e-7, max(0.0, ev.conversation_caki)))
            br.def_omega = float(max(0.0, 0.015 + 0.10 * (1.0 - ev.mean_coverage) + 0.25 * ev.chi_contra))
            arr = br.prime_vector.to_array()
            arr[0] = float(np.clip(0.5 * arr[0] + 0.5 * rec.order_score, 0.05, 0.995))
            arr[2] = float(np.clip(0.5 * arr[2] + 0.5 * rec.knowledge_score, 0.05, 0.995))
            br.prime_vector = PrimeVector.from_array(arr)
            return rec

    def register_topic_delegation(
        self,
        branch_id: str,
        operator_name: str,
        owning_partner: str,
        coverage_score: float = 1.0,
        domain: str = "General",
        note: str = "",
    ) -> None:
        with self._lock:
            br = self.get_or_create_branch(branch_id=branch_id, domain=domain)
            br.session.register_delegation(
                operator_name=operator_name,
                owning_partner=owning_partner,
                coverage_score=coverage_score,
                note=note,
            )
            br.caki = float(min(DEFAULT_V_INF_8 - 1e-7, max(0.0, br.session.current_caki)))

    def check_readiness(
        self,
        branch_id: str,
        l3_reference_caki: Optional[float] = None,
        human_signoff_present: bool = False,
        human_signoff_required: bool = True,
    ) -> PromotionReadiness:
        with self._lock:
            br = self.get_or_create_branch(branch_id=branch_id)
            return br.session.check_l4_promotion_readiness(
                l3_reference_caki=l3_reference_caki,
                l3_caki_floor=self.l3_caki_floor,
                branch_caki=br.caki,
                branch_def_omega=br.def_omega,
                human_signoff_present=human_signoff_present,
                human_signoff_required=human_signoff_required,
            )
