"""
prime_archive.py — Immutable L0-L1 8-Pillar Seed (v_0) & Append-Only Prime Config Chain (OpenGI)
==================================================================================================
Bootstraps OpenGI from all 8 Pillars (P1-P8, Consilience Standard v1.4, v_inf = 0.8929) plus
canonical DEFAULT_REFERENCE_LIBRARY ProofTerms, and tracks append-only versioned Conceptual
Prime configurations (v0 -> v1 -> v2 -> ...) without ever mutating prior anchors.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.consilience_standard import (
    compute_blind_man_excess_matrix,
    verify_cooperation_matrix_invariants,
)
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
from pbi_kernel.mce import KnowledgeLayer

_REJECTION_PRIORITY: Dict[TransportStatus, int] = {
    TransportStatus.REJECTED_CONTRADICTION_BOTTOM: 6,
    TransportStatus.REJECTED_UNSTRATIFIED_ORDER: 5,
    TransportStatus.REJECTED_RESOURCE_BUDGET: 4,
    TransportStatus.REJECTED_SCALAR_COLLISION: 3,
    TransportStatus.REJECTED_EPSILON_EXCEEDED: 2,
    TransportStatus.REJECTED_SOVEREIGNTY_BOUNDARY: 1,
}

# 8-Pillar L0-L1 cold-start axiom definitions (v0)
_EIGHT_PILLAR_SEEDS: Tuple[Tuple[str, Tuple[float, float, float, float, float], ConservationClass, Tuple[str, ...], str], ...] = (
    (
        "P1_Foundations",
        (0.32, 0.36, 0.14, 0.10, 0.08),
        ConservationClass.DEDUCTIVE_LOGICAL,
        ("pillar1_epistemic_axioms", "non_contradiction_invariant", "order_stratification"),
        "Pillar 1 Foundations: Necessary existence, Order/Justice axioms, and logic bedrock.",
    ),
    (
        "P2_Finite_Informational",
        (0.28, 0.30, 0.22, 0.12, 0.08),
        ConservationClass.EPISTEMIC_RETRIEVAL,
        ("pillar2_finite_bounds", "boundary_regularizer", "finite_horizon_progress"),
        "Pillar 2 Finite Informational Realism & Boundary Regularization.",
    ),
    (
        "P3_Actualization",
        (0.24, 0.28, 0.24, 0.14, 0.10),
        ConservationClass.CAUSAL_BALANCED,
        ("pillar3_horizontal_anchoring", "dual_condition_bifurcation", "contractive_banach"),
        "Pillar 3 Actualization Theory: Dual-Condition Bifurcation & Horizontal phi.",
    ),
    (
        "P4_CKT",
        (0.22, 0.34, 0.24, 0.10, 0.10),
        ConservationClass.CONSERVATIVE_FLUX,
        ("pillar4_caki_contraction", "delta_jdc_margin", "landauer_power_bound"),
        "Pillar 4 Computational Knowledge Thermodynamics (CKT) & CAKI stock-flow ODE.",
    ),
    (
        "P5_Cognition",
        (0.20, 0.32, 0.24, 0.14, 0.10),
        ConservationClass.DEDUCTIVE_LOGICAL,
        ("pillar5_11_question_ops", "coexistence_delta", "graded_types"),
        "Pillar 5 Cognitive Epistemology, 11 Q_omega operators & Blind-Man KKT geometry.",
    ),
    (
        "P6_Cosmos",
        (0.26, 0.28, 0.24, 0.12, 0.10),
        ConservationClass.VARIATIONAL_OPTICAL,
        ("pillar6_variational_dynamics", "least_action_stationary", "coupled_saturation"),
        "Pillar 6 Variational Cosmos & Multi-Domain Geometric Mechanics.",
    ),
    (
        "P7_PBI",
        (0.26, 0.32, 0.22, 0.10, 0.10),
        ConservationClass.ORDER_ANTI_CYCLE,
        ("pillar7_ordinal_canonicality", "fdsa_qca_actualizer", "pgsa_safety_stack"),
        "Pillar 7 Prime-Base Intelligence (FDSA -> QCA -> Actualizer -> PGSA).",
    ),
    (
        "P8_Economy",
        (0.22, 0.30, 0.24, 0.12, 0.12),
        ConservationClass.CAUSAL_BALANCED,
        ("pillar8_coex_anti_monopoly", "wisdom_marketplace_paas", "friction_attribution"),
        "Pillar 8 Economic Consilience, CoEx <= v_inf=0.8929 & Friction Attribution.",
    ),
)

_DEFAULT_DOMAIN_SCHEMAS: Dict[str, Tuple[ConservationClass, Tuple[str, ...], KnowledgeLayer, float]] = {
    "Resistor_Equilibrium": (
        ConservationClass.CONSERVATIVE_FLUX,
        ("kirchhoff_current_law", "linear_equilibrium", "acyclic_constraint_graph", "energy_minimizing"),
        KnowledgeLayer.L1_LEXICAL,
        0.91,
    ),
    "Fermat_Least_Time": (
        ConservationClass.VARIATIONAL_OPTICAL,
        ("least_action_stationary", "monotone_path_cost", "geodesic_consistency"),
        KnowledgeLayer.L1_LEXICAL,
        0.92,
    ),
    "Cellular_Homeostasis": (
        ConservationClass.HOMEOSTATIC_BOUNDED,
        ("bounded_metabolic_flux", "negative_feedback_regulation", "viable_set_invariance"),
        KnowledgeLayer.L1_LEXICAL,
        0.86,
    ),
    "Scientific_Fact_Verification": (
        ConservationClass.DEDUCTIVE_LOGICAL,
        ("non_contradiction_invariant", "empirical_grounding", "falsifiable_claim"),
        KnowledgeLayer.L1_LEXICAL,
        0.93,
    ),
    "Knowledge_Retrieval_Anchor": (
        ConservationClass.EPISTEMIC_RETRIEVAL,
        ("immutable_source_provenance", "entropy_compression", "retrieval_consistency"),
        KnowledgeLayer.L1_LEXICAL,
        0.89,
    ),
    "Anti_Repetition_Order": (
        ConservationClass.ORDER_ANTI_CYCLE,
        ("ngram_anti_cycle", "order_stratification", "finite_horizon_progress"),
        KnowledgeLayer.L1_LEXICAL,
        0.90,
    ),
    "Balanced_Causal_Attractor": (
        ConservationClass.CAUSAL_BALANCED,
        ("causal_directionality", "time_step_positivity", "tripartite_balance"),
        KnowledgeLayer.L1_LEXICAL,
        0.88,
    ),
}


@dataclass(frozen=True)
class PrimeConfigVersion:
    version_id: str
    parent_version: Optional[str]
    source_l3_epoch_id: int
    domain_id: str
    prime_profile: Tuple[float, float, float, float, float]
    W_D: np.ndarray
    k_D: float
    D_H: float
    signature: DomainTypeSignature
    proof_term: ProofTerm
    chi_contra: float
    approved_signoff_cert_id: Optional[str] = None


class PrimeConfigArchive:
    """
    Immutable L0-L1 Seed Store + Append-Only Versioned Conceptual Prime Config Registry.
    """

    def __init__(self) -> None:
        self._proofs: Dict[str, ProofTerm] = {}
        self._versions: Dict[str, PrimeConfigVersion] = {}
        self._version_order: List[str] = []
        self._latest_version_id: str = "v0"
        self._bootstrapped: bool = False
        self._lock = threading.RLock()

    @property
    def latest_version_id(self) -> str:
        with self._lock:
            return self._latest_version_id

    @property
    def version_count(self) -> int:
        with self._lock:
            return len(self._version_order)

    def next_version_id(self) -> str:
        with self._lock:
            return f"v{len(self._version_order)}"

    def register_proof(self, proof: ProofTerm) -> None:
        with self._lock:
            if proof.proof_id in self._proofs:
                raise PermissionError(
                    f"Cannot overwrite immutable {self._proofs[proof.proof_id].layer.name} "
                    f"proof anchor '{proof.proof_id}'."
                )
            self._proofs[proof.proof_id] = proof

    def bootstrap_eight_pillars(self) -> str:
        """
        Verify 8x11 Consilience Standard v1.4 invariants and hydrate immutable L0-L1 seed v0.
        """
        with self._lock:
            if self._bootstrapped:
                return "v0"
            if not verify_cooperation_matrix_invariants():
                raise RuntimeError("8x11 P1-P8 cooperation matrix invariant check failed.")
            _, bm_summary = compute_blind_man_excess_matrix()
            if bm_summary["positive_pairs"] != 110 or bm_summary["min_off_diag"] < 0.001:
                raise RuntimeError(f"Blind-Man 11x11 KKT check failed: {bm_summary}")
            if abs(DEFAULT_V_INF_8 - (1.0 / 1.12)) > 1e-12:
                raise RuntimeError(f"8-pillar v_inf mismatch: {DEFAULT_V_INF_8}")

            # 1. Register 8 Pillar L0_AXIOM root seeds
            for idx, (pid, prof, cons_cls, preds, desc) in enumerate(_EIGHT_PILLAR_SEEDS):
                dom = ReferenceDomain(
                    name=pid,
                    profile=prof,
                    k_D=0.38,
                    omega_e_ref=0.88,
                    description=desc,
                )
                sig = DomainTypeSignature(
                    domain_id=pid,
                    prime_profile=prof,
                    universe_level=0,
                    conservation_class=cons_cls,
                    constraints=frozenset(StructuralConstraint(p, True) for p in preds),
                    step_budget=64,
                    min_delta_t=1e-6,
                    omega_e_ref=0.88,
                )
                proof = ProofTerm(
                    proof_id=f"proof_{pid}",
                    signature=sig,
                    reference_domain=dom,
                    layer=KnowledgeLayer.L0_AXIOM,
                    verified_caki=min(0.885, DEFAULT_V_INF_8 - 0.008),
                    normalization_steps=1,
                    description=desc,
                )
                self.register_proof(proof)
                if idx == 0:
                    root_ver = PrimeConfigVersion(
                        version_id="v0",
                        parent_version=None,
                        source_l3_epoch_id=0,
                        domain_id="Eight_Pillar_Seed",
                        prime_profile=prof,
                        W_D=dom.balance_tensor_W_D,
                        k_D=dom.k_D,
                        D_H=float(np.log(1000.0) / np.log(1.0 / dom.k_D)),
                        signature=sig,
                        proof_term=proof,
                        chi_contra=0.0,
                        approved_signoff_cert_id=None,
                    )
                    self._versions["v0"] = root_ver
                    self._version_order.append("v0")
                    self._latest_version_id = "v0"

            # 2. Register 7 canonical ReferenceDomain library schemas as immutable L1 seeds
            for dom in DEFAULT_REFERENCE_LIBRARY:
                cons_cls, pred_names, layer, caki = _DEFAULT_DOMAIN_SCHEMAS[dom.name]
                sig = DomainTypeSignature(
                    domain_id=dom.name,
                    prime_profile=dom.profile,
                    universe_level=0,
                    conservation_class=cons_cls,
                    constraints=frozenset(StructuralConstraint(p, True) for p in pred_names),
                    step_budget=64,
                    min_delta_t=1e-6,
                    omega_e_ref=dom.omega_e_ref,
                )
                proof = ProofTerm(
                    proof_id=f"proof_{dom.name}",
                    signature=sig,
                    reference_domain=dom,
                    layer=layer,
                    verified_caki=min(caki, DEFAULT_V_INF_8 - 0.005),
                    normalization_steps=1,
                    description=dom.description,
                )
                self.register_proof(proof)

            self._bootstrapped = True
            return "v0"

    def append_version(self, version: PrimeConfigVersion) -> None:
        with self._lock:
            if version.version_id == "v0" or version.version_id in self._versions:
                raise PermissionError(f"Cannot overwrite immutable version '{version.version_id}'.")
            self.register_proof(version.proof_term)
            self._versions[version.version_id] = version
            self._version_order.append(version.version_id)
            self._latest_version_id = version.version_id

    def get_version(self, version_id: str) -> PrimeConfigVersion:
        with self._lock:
            return self._versions[version_id]

    def list_versions(self) -> Tuple[PrimeConfigVersion, ...]:
        with self._lock:
            return tuple(self._versions[vid] for vid in self._version_order)

    def get_proof(self, proof_id: str) -> ProofTerm:
        with self._lock:
            return self._proofs[proof_id]

    def list_proofs(self) -> Tuple[ProofTerm, ...]:
        with self._lock:
            return tuple(self._proofs.values())

    def query_best_transport(
        self,
        target_sig: DomainTypeSignature,
        max_epsilon: float,
        regularizer: Optional[BoundaryRegularizer] = None,
    ) -> TransportResult:
        reg = regularizer or BoundaryRegularizer()
        with self._lock:
            proofs = list(self._proofs.values())
        if not proofs:
            return TransportResult(
                status=TransportStatus.REJECTED_EPSILON_EXCEEDED,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=0.0,
                source_proof=None,
                transported_W_D=None,
                transported_k_D=None,
                diagnostics=("PrimeConfigArchive is empty.",),
            )

        wf_ok, wf_status, wf_msgs = target_sig.check_well_formed()
        if not wf_ok and wf_status is not None:
            return TransportResult(
                status=wf_status,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=0.0,
                source_proof=None,
                transported_W_D=None,
                transported_k_D=None,
                diagnostics=wf_msgs,
            )

        admissible_results: List[TransportResult] = []
        rejected_results: List[TransportResult] = []
        for proof in proofs:
            res = reg.check_and_transport(proof, target_sig, max_epsilon=max_epsilon)
            if res.admissible:
                admissible_results.append(res)
            else:
                rejected_results.append(res)

        if admissible_results:
            admissible_results.sort(
                key=lambda r: (
                    r.epsilon,
                    -(r.source_proof.verified_caki if r.source_proof is not None else 0.0),
                    -r.scalar_cosine,
                )
            )
            return admissible_results[0]

        rejected_results.sort(
            key=lambda r: (
                -_REJECTION_PRIORITY.get(r.status, 0),
                -r.scalar_cosine,
                r.epsilon,
            )
        )
        return rejected_results[0]
