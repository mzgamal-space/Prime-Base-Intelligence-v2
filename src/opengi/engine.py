"""
engine.py — OpenGIEngine (Tier 1 Logic, Math, Oracle Stopping & Dynamic Prime Configurator)
===========================================================================================
Zero-LLM Tier-1 model owning MCE Complexity (c) and immutable L0-L1 8-Pillar seeds (v0):
  - Deductive symbolic/algebraic solver & Curry-Howard BoundaryRegularizer
  - VerifiedKnowledgeOracle stopping & MissingInfoQuery emission (Comment 1)
  - Stratified epoch-(t-1) Conceptual Prime evolution with OpenDC sign-off escalation
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, FrozenSet, Optional, Sequence, Tuple

import numpy as np

from opengi.evolution import DynamicPrimeEvolutionEngine
from opengi.prime_archive import PrimeConfigArchive
from opengi.symbolic_solver import BoundedSymbolicSolver
from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.curry_howard import (
    BoundaryRegularizer,
    ConservationClass,
    DomainTypeSignature,
    StructuralConstraint,
    TransportResult,
    TransportStatus,
)
from pbi_kernel.knowledge_oracle import (
    EnoughThinkingOracleController,
    InMemoryVerifiedKnowledgeOracle,
    VerifiedKnowledgeOracle,
)
from pbi_kernel.tier_router import ExecutionTier, TierRouter
from prime_bus.errors import BusValidationError
from prime_bus.schemas import (
    BusEndpoint,
    BusEnvelope,
    HumanSignOffCertificate,
    HumanSignOffRequest,
    L3SnapshotResponse,
    MCEGatewayMetrics,
    MessageKind,
    MissingInfoQuery,
    PrimeAnalogyPacket,
    PrimeConfigEvolutionDelta,
)
from prime_bus.transport import PrimeBusTransport


class OpenGIEngine:
    """
    Tier 1 (`STRICT`) Symbolic Logic, Curry-Howard Proof Transport & Dynamic Prime Configurator.
    """

    def __init__(
        self,
        oracle: Optional[VerifiedKnowledgeOracle] = None,
        step_budget: int = 64,
        timeout_s: float = 2.0,
        auto_bootstrap: bool = True,
        enforce_per_domain_monotonicity: bool = False,
    ) -> None:
        self.archive = PrimeConfigArchive()
        self.solver = BoundedSymbolicSolver(step_budget=step_budget, timeout_s=timeout_s)
        self.regularizer = BoundaryRegularizer()
        self.tier_router = TierRouter()
        self.oracle: VerifiedKnowledgeOracle = oracle or InMemoryVerifiedKnowledgeOracle()
        self.oracle_controller = EnoughThinkingOracleController(oracle=self.oracle)
        self.evolution = DynamicPrimeEvolutionEngine(
            archive=self.archive,
            solver=self.solver,
            regularizer=self.regularizer,
            enforce_per_domain_monotonicity=enforce_per_domain_monotonicity,
        )
        self._bus: Optional[PrimeBusTransport] = None
        if auto_bootstrap:
            self.bootstrap_eight_pillars()

    def bootstrap_eight_pillars(self) -> str:
        """Initialize immutable L0-L1 seed v0 from P1-P8 (8x11 Consilience Standard v1.4)."""
        return self.archive.bootstrap_eight_pillars()

    def verify_and_transport(
        self,
        ref_proof_id: str,
        target_sig: DomainTypeSignature,
        max_epsilon: float = 0.05,
    ) -> TransportResult:
        proof = self.archive.get_proof(ref_proof_id)
        return self.regularizer.check_and_transport(proof, target_sig, max_epsilon=max_epsilon)

    def deduce_prime_config(
        self,
        domain_id: str,
        target_sig: DomainTypeSignature,
        requested_operators: Tuple[str, ...] = ("How",),
        required_predicates: Sequence[str] = (),
        I_nc: float = 420.0,
        epoch_id: int = 0,
        target_endpoint: BusEndpoint = BusEndpoint.OPENDI,
    ) -> Tuple[PrimeAnalogyPacket, Optional[MissingInfoQuery]]:
        """
        Derive Delta_JDC-compliant [O, J, K, M, P], W_D, k_D, and transport status (or abstain cleanly),
        consulting VerifiedKnowledgeOracle to halt and emit MissingInfoQuery when premises are missing.
        """
        max_eps = 0.05
        if requested_operators:
            tiers = [
                self.tier_router.route(op, required_operators=(op,)).underlying_strictness_tier
                for op in requested_operators
            ]
            if ExecutionTier.TIER2_GRADED in tiers:
                max_eps = 0.55

        # 1. Verified Knowledge / Peer-Review Oracle corroboration check (Comment 1)
        missing_query: Optional[MissingInfoQuery] = None
        if required_predicates:
            self.oracle_controller.reset()
            _ = self.oracle_controller.evaluate_step(
                step_idx=1,
                domain_id=domain_id,
                required_predicates=required_predicates,
                I_nc=max(60.0, I_nc * 0.5),
            )
            verdict = self.oracle_controller.evaluate_step(
                step_idx=2,
                domain_id=domain_id,
                required_predicates=required_predicates,
                I_nc=I_nc,
            )
            if verdict.action == "HALT_MISSING_INFO" and verdict.missing_info is not None:
                missing_query = MissingInfoQuery(
                    query_id=f"miq_{uuid.uuid4().hex[:10]}",
                    requester=BusEndpoint.OPENGI,
                    domain_id=domain_id,
                    missing_predicates=verdict.missing_info.missing_predicates,
                    missing_operators=verdict.missing_info.missing_operators,
                    recommended_sources=verdict.missing_info.recommended_sources,
                    reason=verdict.missing_info.reason,
                )

        # 2. Symbolic solver optimization + Curry-Howard archive transport check
        derived = self.solver.optimize_prime_config(
            raw_profile=target_sig.prime_profile,
            domain_mass=float(max(1, len(target_sig.constraints))),
        )
        transport = self.archive.query_best_transport(
            target_sig=target_sig,
            max_epsilon=max_eps,
            regularizer=self.regularizer,
        )

        w_mat = (
            transport.transported_W_D
            if (transport.admissible and transport.transported_W_D is not None)
            else derived.W_D
        )
        w_diag = tuple(float(x) for x in np.diag(w_mat))
        k_d = float(transport.transported_k_D) if transport.transported_k_D is not None else derived.k_D
        caki_val = (
            float(transport.source_proof.verified_caki)
            if (transport.admissible and transport.source_proof is not None)
            else min(0.75, DEFAULT_V_INF_8 - 0.1)
        )

        t_status = transport.status
        admissible_now = bool(transport.admissible and missing_query is None)
        if missing_query is not None and transport.admissible:
            t_status = TransportStatus.REJECTED_EPSILON_EXCEEDED

        pkt = PrimeAnalogyPacket(
            packet_id=f"pkt_gi_{uuid.uuid4().hex[:10]}",
            kind=MessageKind.ANALOGY_TRANSPORT_RESP,
            source=BusEndpoint.OPENGI,
            target=target_endpoint,
            epoch_id=int(epoch_id),
            universe_level=target_sig.universe_level,
            domain_id=domain_id,
            prime_profile=target_sig.prime_profile,
            conservation_class=target_sig.conservation_class,
            constraints_present=tuple(sorted(str(c) for c in target_sig.constraints)),
            reg_residuals=tuple(sorted(str(c) for c in transport.residual_obligations)),
            step_budget=target_sig.step_budget,
            min_delta_t=target_sig.min_delta_t,
            W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
            W_D_full=None,
            k_D=k_d,
            D_H=derived.D_H,
            epsilon=float(transport.epsilon if admissible_now else 1.0),
            transport_status=t_status,
            mce_gateway=MCEGatewayMetrics(
                mass_m=float(max(1, len(target_sig.constraints))),
                complexity_c=float(
                    transport.normalization_steps_used if transport.normalization_steps_used > 0 else derived.steps_used
                ),
                entropy_def_omega=0.0 if admissible_now else 1.0,
                caki_snapshot=caki_val if admissible_now else 0.0,
            ),
            proof_ref_id=(transport.source_proof.proof_id if transport.source_proof is not None else None),
            prime_config_version=self.archive.latest_version_id,
        )
        return pkt, missing_query

    def evolve_from_l3_snapshot(
        self,
        snapshot: L3SnapshotResponse,
        bus: Optional[PrimeBusTransport] = None,
        domain_constraints: Optional[Dict[str, FrozenSet[StructuralConstraint]]] = None,
        domain_conservation: Optional[Dict[str, ConservationClass]] = None,
    ) -> Tuple[
        Tuple[PrimeConfigEvolutionDelta, ...],
        Tuple[HumanSignOffRequest, ...],
        Tuple[HumanSignOffCertificate, ...],
    ]:
        outcomes = self.evolution.evolve_from_snapshot(
            snapshot=snapshot,
            domain_constraints=domain_constraints,
            domain_conservation=domain_conservation,
        )
        deltas: List[PrimeConfigEvolutionDelta] = []
        reqs: List[HumanSignOffRequest] = []
        certs: List[HumanSignOffCertificate] = []

        for out in outcomes:
            deltas.append(out.delta)
            if out.admitted_autonomously:
                if bus is not None:
                    bus.send(
                        BusEnvelope(
                            source=BusEndpoint.OPENGI,
                            target=BusEndpoint.OPENDC,
                            kind=MessageKind.PRIME_EVOLUTION_DELTA,
                            payload=out.delta,
                        )
                    )
            elif out.signoff_request is not None:
                reqs.append(out.signoff_request)
                if bus is not None:
                    cert = bus.send(
                        BusEnvelope(
                            source=BusEndpoint.OPENGI,
                            target=BusEndpoint.OPENDC,
                            kind=MessageKind.HUMAN_SIGNOFF_REQ,
                            payload=out.signoff_request,
                        )
                    )
                    if isinstance(cert, HumanSignOffCertificate):
                        certs.append(cert)
                        self.evolution.admit_signed_evolution(out.delta.evolution_id, cert)

        return tuple(deltas), tuple(reqs), tuple(certs)

    def get_complexity_metrics(self, domain_id: str) -> MCEGatewayMetrics:
        versions = [v for v in self.archive.list_versions() if v.domain_id == domain_id]
        if versions:
            latest = versions[-1]
            return MCEGatewayMetrics(
                mass_m=float(max(1, len(latest.signature.constraints))),
                complexity_c=float(latest.proof_term.normalization_steps + latest.signature.universe_level + 1),
                entropy_def_omega=max(0.0, 1.0 - latest.proof_term.verified_caki),
                caki_snapshot=latest.proof_term.verified_caki,
            )
        proofs = [p for p in self.archive.list_proofs() if p.signature.domain_id == domain_id]
        if proofs:
            pr = proofs[-1]
            return MCEGatewayMetrics(
                mass_m=float(max(1, len(pr.signature.constraints))),
                complexity_c=float(pr.normalization_steps + pr.signature.universe_level + 1),
                entropy_def_omega=max(0.0, 1.0 - pr.verified_caki),
                caki_snapshot=pr.verified_caki,
            )
        return MCEGatewayMetrics(mass_m=1.0, complexity_c=1.0, entropy_def_omega=0.1, caki_snapshot=0.5)

    def get_role_telemetry_summary(self) -> Dict[str, Any]:
        """Summarize OpenGI role measurement: Justified Justice (J) enabled by M tempered by P -> OK_living."""
        with self.evolution._lock:
            domain_ok = dict(self.evolution._domain_ok_living)
            latest_results = {
                dom: {
                    "ok_living": round(res.ok_living, 6),
                    "tau_mercy_disc": round(res.tau_mercy_disc, 6),
                    "k_D": round(res.k_D, 6),
                    "epoch_id": res.epoch_id,
                    "delta_ok_living": (
                        round(res.delta_ok_living, 6) if res.delta_ok_living is not None else None
                    ),
                }
                for dom, res in self.evolution.last_ok_living_by_domain.items()
            }
        latest_ok = list(domain_ok.values())[-1] if domain_ok else None
        return {
            "model": "OpenGI",
            "role": "Justified Justice (J), enabled by Mercy (M), tempered by Power (P) -> Living Ordered Knowledge",
            "latest_version": self.archive.latest_version_id,
            "enforce_per_domain_monotonicity": self.evolution.enforce_per_domain_monotonicity,
            "latest_ok_living": latest_ok,
            "domain_ok_living": domain_ok,
            "domain_details": latest_results,
        }

    def attach_to_bus(self, bus: PrimeBusTransport) -> None:
        self._bus = bus
        bus.subscribe(BusEndpoint.OPENGI, self.handle_bus_envelope)

    def handle_bus_envelope(self, envelope: BusEnvelope) -> Any:
        if envelope.target != BusEndpoint.OPENGI:
            raise BusValidationError(f"OpenGIEngine received envelope for '{envelope.target.value}'.")

        kind = envelope.kind
        payload = envelope.payload

        if kind == MessageKind.L3_SNAPSHOT_READ_RESP:
            deltas, reqs, certs = self.evolve_from_l3_snapshot(payload, bus=self._bus)
            return {
                "latest_version": self.archive.latest_version_id,
                "evolutions": [d.evolution_id for d in deltas],
                "signoff_requests": list(reqs),
                "certificates": list(certs),
            }

        if kind == MessageKind.HUMAN_SIGNOFF_CERT:
            if not isinstance(payload, HumanSignOffCertificate):
                raise BusValidationError("HUMAN_SIGNOFF_CERT expects HumanSignOffCertificate payload.")
            with self.evolution._lock:
                matches = [
                    evo_id
                    for evo_id, (out, _) in self.evolution._pending.items()
                    if out.signoff_request is not None and out.signoff_request.signoff_req_id == payload.signoff_req_id
                ]
            admitted = any(self.evolution.admit_signed_evolution(eid, payload) for eid in matches)
            return {"admitted": admitted, "latest_version": self.archive.latest_version_id}

        if kind == MessageKind.ANALOGY_TRANSPORT_REQ:
            if not isinstance(payload, PrimeAnalogyPacket):
                raise BusValidationError("ANALOGY_TRANSPORT_REQ expects PrimeAnalogyPacket payload.")
            sig = DomainTypeSignature(
                domain_id=payload.domain_id,
                prime_profile=payload.prime_profile,
                universe_level=payload.universe_level,
                conservation_class=payload.conservation_class,
                constraints=frozenset(
                    StructuralConstraint(s.lstrip("~").strip(), not s.strip().startswith("~"))
                    for s in payload.constraints_present
                    if s.strip()
                ),
                step_budget=payload.step_budget,
                min_delta_t=payload.min_delta_t,
            )
            pkt, _ = self.deduce_prime_config(
                domain_id=payload.domain_id,
                target_sig=sig,
                epoch_id=payload.epoch_id,
                target_endpoint=envelope.source,
            )
            return pkt

        return payload
