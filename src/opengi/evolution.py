"""
evolution.py — Stratified Dynamic Conceptual Prime Evolution Engine (OpenGI)
=============================================================================
Implements continuous Conceptual Prime evolution ("Analogies Never Stop") strictly respecting:
  1. Stratified OpenGI <-> OpenDI Read Law: only immutable L2-L3 objects from epoch < current_epoch.
  2. Zero-overwrite immutability of v0 (8 Pillars) and all historical versions.
  3. Autonomous admission gate ONLY when chi_contra == 0.0, Delta_JDC >= 0.05, W_D > 0,
     k_D in (0, 1), p19_conflict_detected == False, and touches_tier3_boundary == False.
  4. Automatic escalation to OpenDC (`HUMAN_SIGNOFF_REQ`) on P-19 conflicts or Tier-3 impact.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from opengi.prime_archive import PrimeConfigArchive, PrimeConfigVersion
from opengi.symbolic_solver import BoundedSymbolicSolver
from pbi_kernel.curry_howard import (
    BoundaryRegularizer,
    ConservationClass,
    DomainTypeSignature,
    ProofTerm,
    StructuralConstraint,
    TransportStatus,
)
from pbi_kernel.fdsa import ReferenceDomain
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.role_metrics import LivingOrderedKnowledgeResult, compute_living_ordered_knowledge
from prime_bus.errors import BusStratificationError
from prime_bus.schemas import (
    BusEndpoint,
    HumanSignOffCertificate,
    HumanSignOffRequest,
    L3SnapshotItem,
    L3SnapshotResponse,
    MCEGatewayMetrics,
    MessageKind,
    PrimeAnalogyPacket,
    PrimeConfigEvolutionDelta,
    RoleMeasurementTelemetry,
)


@dataclass(frozen=True)
class EvolutionOutcome:
    delta: PrimeConfigEvolutionDelta
    admitted_autonomously: bool
    signoff_request: Optional[HumanSignOffRequest]
    pending_version: Optional[PrimeConfigVersion]
    reason: str


class DynamicPrimeEvolutionEngine:
    """
    Synthesizes versioned Conceptual Prime configurations v_k -> v_{k+1} from stratified
    epoch-(t-1) OpenDI L2-L3 snapshots.
    """

    def __init__(
        self,
        archive: PrimeConfigArchive,
        solver: Optional[BoundedSymbolicSolver] = None,
        regularizer: Optional[BoundaryRegularizer] = None,
        eps_conflict: float = 0.0225,
        enforce_per_domain_monotonicity: bool = False,
    ) -> None:
        self.archive = archive
        self.solver = solver or BoundedSymbolicSolver()
        self.regularizer = regularizer or BoundaryRegularizer()
        self.eps_conflict = float(eps_conflict)
        self.enforce_per_domain_monotonicity = bool(enforce_per_domain_monotonicity)
        self._domain_ok_living: Dict[str, float] = {}
        self.last_ok_living_by_domain: Dict[str, LivingOrderedKnowledgeResult] = {}
        self._pending: Dict[str, Tuple[EvolutionOutcome, PrimeConfigVersion]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_snapshot_stratification(snapshot: L3SnapshotResponse) -> None:
        for item in snapshot.items:
            if item.layer not in (int(KnowledgeLayer.L2_SCIENTIFIC), int(KnowledgeLayer.L3_CROSS_DOMAIN)):
                raise BusStratificationError(
                    f"Stratification violation in OpenGI: '{item.mce_id}' has layer={item.layer} (must be L2 or L3)."
                )
            if item.epoch_id >= snapshot.current_synthesis_epoch:
                raise BusStratificationError(
                    f"Stratification violation in OpenGI: '{item.mce_id}' has epoch={item.epoch_id} "
                    f">= current_synthesis_epoch={snapshot.current_synthesis_epoch}."
                )

    @staticmethod
    def _touches_tier3(cons_cls: ConservationClass, constraints: FrozenSet[StructuralConstraint]) -> bool:
        if cons_cls == ConservationClass.NORMATIVE_SOVEREIGN:
            return True
        tier3_keywords = ("sovereignty", "should", "ought", "who", "ethical", "moral", "human_signoff")
        for c in constraints:
            if any(kw in c.predicate for kw in tier3_keywords):
                return True
        return False

    def _find_existing_domain_versions(self, domain: str) -> List[PrimeConfigVersion]:
        return [v for v in self.archive.list_versions() if v.domain_id == domain]

    def evolve_from_snapshot(
        self,
        snapshot: L3SnapshotResponse,
        domain_constraints: Optional[Dict[str, FrozenSet[StructuralConstraint]]] = None,
        domain_conservation: Optional[Dict[str, ConservationClass]] = None,
    ) -> Tuple[EvolutionOutcome, ...]:
        self._validate_snapshot_stratification(snapshot)
        outcomes: List[EvolutionOutcome] = []

        for item in snapshot.items:
            cons_cls = (domain_conservation or {}).get(item.domain, ConservationClass.CAUSAL_BALANCED)
            c_set = (domain_constraints or {}).get(
                item.domain,
                frozenset(
                    {
                        StructuralConstraint(f"grounded_{item.domain.lower()}", True),
                        StructuralConstraint("non_contradiction_invariant", True),
                    }
                ),
            )
            chi_self, _ = self.solver.check_predicate_consistency(c_set)

            # Check existing domain proofs / versions for polarity conflicts or P-19 conflict-zone friction
            prior_versions = self._find_existing_domain_versions(item.domain)
            existing_proofs = [
                pr for pr in self.archive.list_proofs() if pr.signature.domain_id == item.domain
            ]
            combined_constraints: List[StructuralConstraint] = list(c_set)
            for pr in existing_proofs:
                combined_constraints.extend(pr.signature.constraints)
            chi_archive, conflict_preds = self.solver.check_predicate_consistency(combined_constraints)
            chi_contra = max(chi_self, chi_archive)

            derived = self.solver.optimize_prime_config(
                raw_profile=item.prime_profile,
                domain_mass=item.mass,
            )
            with self._lock:
                prior_ok_living = self._domain_ok_living.get(item.domain)
            ok_res = compute_living_ordered_knowledge(
                caki=item.caki,
                k_D=derived.k_D,
                def_omega=item.def_omega,
                chi_contra=chi_contra,
                epsilon=0.0 if chi_contra == 0.0 else 1.0,
                steps_used=derived.steps_used,
                step_budget=64,
                complexity_c=item.complexity,
                epoch_id=item.epoch_id,
                domain_id=item.domain,
                prior_ok_living=prior_ok_living,
            )
            monotonicity_regression = bool(
                self.enforce_per_domain_monotonicity
                and ok_res.delta_ok_living is not None
                and ok_res.delta_ok_living < -1e-9
            )

            # Detect P-19 conflict conditions or class shifts
            p19_conflict = bool(item.def_omega > 0.15)
            for pr in existing_proofs:
                if pr.signature.conservation_class != cons_cls:
                    p19_conflict = True
            for pv in prior_versions:
                if abs(item.caki - pv.proof_term.verified_caki) < self.eps_conflict:
                    l2 = float(
                        np.linalg.norm(
                            np.asarray(derived.prime_profile, dtype=np.float64)
                            - np.asarray(pv.prime_profile, dtype=np.float64)
                        )
                    )
                    if l2 > 0.15:
                        p19_conflict = True

            touches_tier3 = self._touches_tier3(cons_cls, c_set)

            with self._lock:
                from_ver = self.archive.latest_version_id
                to_ver = self.archive.next_version_id()
                # Reserve deterministic unique suffix when processing batch items cleanly
                pending_offset = sum(1 for k in self._pending if k.startswith(f"evo_{item.mce_id}_"))
                if any(o.delta.to_version == to_ver for o in outcomes):
                    # Advance sequential candidate version index
                    base_num = int(self.archive.latest_version_id.lstrip("v")) + len(outcomes) + 1
                    to_ver = f"v{base_num}"

            universe_lvl = max(1, int(item.layer) - 1)
            sig = DomainTypeSignature(
                domain_id=item.domain,
                prime_profile=derived.prime_profile,
                universe_level=universe_lvl,
                depends_on_domains=("P1_Foundations",),
                depends_on_levels=(0,),
                conservation_class=cons_cls,
                constraints=c_set,
                step_budget=64,
                min_delta_t=1e-6,
                omega_e_ref=float(max(-1.0, min(1.0, 2.0 * item.caki - 1.0))),
            )

            requires_signoff = bool(chi_contra > 0.0 or p19_conflict or touches_tier3 or monotonicity_regression)
            w_diag = tuple(float(x) for x in np.diag(derived.W_D))
            evo_id = f"evo_{item.mce_id}_{to_ver}_{uuid.uuid4().hex[:6]}"
            gi_telemetry = RoleMeasurementTelemetry(
                model_role="OPENGI",
                primary_metric_name="ok_living",
                primary_metric_value=ok_res.ok_living,
                secondary_metric_name="k_D",
                secondary_metric_value=derived.k_D,
                epoch_id=item.epoch_id,
                delta_ok_living=ok_res.delta_ok_living,
                recommended_action=(
                    "ESCALATE_OK_LIVING_REGRESSION"
                    if monotonicity_regression
                    else "EVOLVE_LIVING_ORDERED_KNOWLEDGE"
                ),
                mode="active" if self.enforce_per_domain_monotonicity else "shadow",
            )
            pkt = PrimeAnalogyPacket(
                packet_id=f"pkt_{evo_id}",
                kind=MessageKind.PRIME_EVOLUTION_DELTA,
                source=BusEndpoint.OPENGI,
                target=BusEndpoint.OPENDC if requires_signoff else BusEndpoint.OPENDI,
                epoch_id=item.epoch_id,
                universe_level=universe_lvl,
                domain_id=item.domain,
                prime_profile=derived.prime_profile,
                conservation_class=cons_cls,
                constraints_present=tuple(sorted(str(c) for c in c_set)),
                reg_residuals=(),
                step_budget=64,
                min_delta_t=1e-6,
                W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
                W_D_full=None,
                k_D=derived.k_D,
                D_H=derived.D_H,
                epsilon=0.0 if chi_contra == 0.0 else 1.0,
                transport_status=(
                    TransportStatus.EXACT_TRANSPORT
                    if chi_contra == 0.0
                    else TransportStatus.REJECTED_CONTRADICTION_BOTTOM
                ),
                mce_gateway=MCEGatewayMetrics(
                    mass_m=item.mass,
                    complexity_c=item.complexity,
                    entropy_def_omega=item.def_omega,
                    caki_snapshot=item.caki,
                ),
                proof_ref_id=f"proof_{item.domain}_{to_ver}",
                prime_config_version=to_ver,
            )

            delta = PrimeConfigEvolutionDelta(
                evolution_id=evo_id,
                from_version=from_ver,
                to_version=to_ver,
                source_l3_epoch_id=item.epoch_id,
                domain_id=item.domain,
                new_packet=pkt,
                chi_contra=chi_contra,
                p19_conflict_detected=p19_conflict,
                touches_tier3_boundary=touches_tier3,
                requires_opendc_signoff=requires_signoff,
                role_telemetry=gi_telemetry,
            )

            ref_dom = ReferenceDomain(
                name=f"{item.domain}_{to_ver}",
                profile=derived.prime_profile,
                k_D=derived.k_D,
                omega_e_ref=sig.omega_e_ref,
                description=f"OpenGI evolved config {to_ver} from L3 snapshot '{item.mce_id}'",
            )
            # Build ProofTerm only if well-formed (chi_contra_self == 0)
            proof = (
                ProofTerm(
                    proof_id=f"proof_{item.domain}_{to_ver}_{uuid.uuid4().hex[:6]}",
                    signature=sig,
                    reference_domain=ref_dom,
                    layer=KnowledgeLayer.L1_LEXICAL,
                    verified_caki=min(0.89, max(0.50, item.caki)),
                    normalization_steps=max(1, derived.steps_used),
                    description=ref_dom.description,
                )
                if chi_self == 0.0
                else None
            )

            if not requires_signoff and derived.jdc_compliant and proof is not None:
                ver = PrimeConfigVersion(
                    version_id=to_ver,
                    parent_version=from_ver,
                    source_l3_epoch_id=item.epoch_id,
                    domain_id=item.domain,
                    prime_profile=derived.prime_profile,
                    W_D=derived.W_D,
                    k_D=derived.k_D,
                    D_H=derived.D_H,
                    signature=sig,
                    proof_term=proof,
                    chi_contra=0.0,
                    approved_signoff_cert_id=None,
                )
                self.archive.append_version(ver)
                with self._lock:
                    self._domain_ok_living[item.domain] = ok_res.ok_living
                    self.last_ok_living_by_domain[item.domain] = ok_res
                outcomes.append(
                    EvolutionOutcome(
                        delta=delta,
                        admitted_autonomously=True,
                        signoff_request=None,
                        pending_version=None,
                        reason=f"Autonomously evolved {from_ver} -> {to_ver} (chi_contra=0, Delta_JDC>=0.05).",
                    )
                )
            else:
                so_req = HumanSignOffRequest(
                    signoff_req_id=f"gi_evo_{evo_id}",
                    requester=BusEndpoint.OPENGI,
                    reason_kind="OPENGI_CONFLICT_EVOLUTION",
                    summary=(
                        f"OpenGI evolution {from_ver} -> {to_ver} for '{item.domain}' escalated: "
                        f"chi_contra={chi_contra}, p19_conflict={p19_conflict}, tier3={touches_tier3}, "
                        f"monotonicity_regression={monotonicity_regression}, conflicts={sorted(conflict_preds)}."
                    ),
                    payload_digest_sha256=pkt.schema_hash,
                    l4_caki=item.caki,
                )
                pending_ver = (
                    PrimeConfigVersion(
                        version_id=to_ver,
                        parent_version=from_ver,
                        source_l3_epoch_id=item.epoch_id,
                        domain_id=item.domain,
                        prime_profile=derived.prime_profile,
                        W_D=derived.W_D,
                        k_D=derived.k_D,
                        D_H=derived.D_H,
                        signature=sig,
                        proof_term=proof,
                        chi_contra=chi_contra,
                        approved_signoff_cert_id=None,
                    )
                    if proof is not None
                    else None
                )
                out = EvolutionOutcome(
                    delta=delta,
                    admitted_autonomously=False,
                    signoff_request=so_req,
                    pending_version=pending_ver,
                    reason=so_req.summary,
                )
                if pending_ver is not None:
                    with self._lock:
                        self._pending[evo_id] = (out, pending_ver)
                outcomes.append(out)

        return tuple(outcomes)

    def admit_signed_evolution(self, evolution_id: str, cert: HumanSignOffCertificate) -> bool:
        with self._lock:
            pair = self._pending.get(evolution_id)
            if pair is None:
                return False
            out, ver = pair
            if not cert.approved:
                return False
            if cert.signed_payload_digest != out.delta.new_packet.schema_hash:
                return False
            # Hard safety: even sign-off cannot admit an explicit bottom contradiction (chi_contra > 0)
            if out.delta.chi_contra > 0.0:
                return False
            self._pending.pop(evolution_id)

        signed_ver = PrimeConfigVersion(
            version_id=ver.version_id,
            parent_version=ver.parent_version,
            source_l3_epoch_id=ver.source_l3_epoch_id,
            domain_id=ver.domain_id,
            prime_profile=ver.prime_profile,
            W_D=ver.W_D,
            k_D=ver.k_D,
            D_H=ver.D_H,
            signature=ver.signature,
            proof_term=ver.proof_term,
            chi_contra=0.0,
            approved_signoff_cert_id=cert.cert_id,
        )
        self.archive.append_version(signed_ver)
        if out.delta.role_telemetry is not None:
            with self._lock:
                self._domain_ok_living[ver.domain_id] = float(out.delta.role_telemetry.primary_metric_value)
        return True
