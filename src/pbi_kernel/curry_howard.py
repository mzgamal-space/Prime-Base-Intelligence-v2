"""
curry_howard.py — Graded, Resource-Bounded Dependent Type Theory over Conceptual Primes
======================================================================================
Core pbi_kernel v2.0.0 type theory mapping the 5 Conceptual Primes in canonical index order:
  PRIME_ORDER = ("O", "J", "K", "M", "P")  ->  0: O, 1: J, 2: K, 3: M, 4: P

Maps each Prime to its Curry–Howard type-theoretic role:
  - Order (O):     Syntactic well-formedness & universe stratification (prevents unstratified loops)
  - Justice (J):   Soundness, type inhabitation, conservation class rho_cons, and non-contradiction (chi_contra == 0)
  - Knowledge (K): Verified proof archive p : tau in immutable L0-L3 MCE layers
  - Mercy (M):     Graded subtyping / epsilon-equivalence (tau_ref ~=_{eps} tau_tgt) + Reg residual obligations
  - Power (P):     Linear / resource-bounded strong normalization (step_budget < inf, min_delta_t > 0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from pbi_kernel.fdsa import ReferenceDomain
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.primes import PRIME_ORDER

assert PRIME_ORDER == ("O", "J", "K", "M", "P"), "Canonical [O, J, K, M, P] index invariant violated."

MAX_FINITE_STEP_BUDGET = 10_000_000


class ConservationClass(str, Enum):
    """Domain conservation & causal regime class rho_cons preventing false-positive analogies."""

    CONSERVATIVE_FLUX = "CONSERVATIVE_FLUX"
    VARIATIONAL_OPTICAL = "VARIATIONAL_OPTICAL"
    HOMEOSTATIC_BOUNDED = "HOMEOSTATIC_BOUNDED"
    DEDUCTIVE_LOGICAL = "DEDUCTIVE_LOGICAL"
    EPISTEMIC_RETRIEVAL = "EPISTEMIC_RETRIEVAL"
    ORDER_ANTI_CYCLE = "ORDER_ANTI_CYCLE"
    CAUSAL_BALANCED = "CAUSAL_BALANCED"
    DISSIPATIVE_STOCHASTIC = "DISSIPATIVE_STOCHASTIC"
    NORMATIVE_SOVEREIGN = "NORMATIVE_SOVEREIGN"


class TransportStatus(str, Enum):
    """Outcome codes produced by BoundaryRegularizer type-checking and proof transport."""

    EXACT_TRANSPORT = "EXACT_TRANSPORT"
    GRADED_TRANSPORT = "GRADED_TRANSPORT"
    BOUNDARY_ONLY_PASS = "BOUNDARY_ONLY_PASS"
    REJECTED_CONTRADICTION_BOTTOM = "REJECTED_CONTRADICTION_BOTTOM"
    REJECTED_UNSTRATIFIED_ORDER = "REJECTED_UNSTRATIFIED_ORDER"
    REJECTED_RESOURCE_BUDGET = "REJECTED_RESOURCE_BUDGET"
    REJECTED_SCALAR_COLLISION = "REJECTED_SCALAR_COLLISION"
    REJECTED_EPSILON_EXCEEDED = "REJECTED_EPSILON_EXCEEDED"
    REJECTED_SOVEREIGNTY_BOUNDARY = "REJECTED_SOVEREIGNTY_BOUNDARY"


@dataclass(frozen=True)
class StructuralConstraint:
    """Atomic domain invariant predicate with polarity (A or ~A) in C_D."""

    predicate: str
    polarity: bool = True

    def __post_init__(self) -> None:
        norm = str(self.predicate).strip().lower()
        if not norm:
            raise ValueError("StructuralConstraint predicate must be non-empty.")
        object.__setattr__(self, "predicate", norm)
        object.__setattr__(self, "polarity", bool(self.polarity))

    def negated(self) -> "StructuralConstraint":
        """Return opposite-polarity constraint (~A for A, A for ~A)."""
        return StructuralConstraint(predicate=self.predicate, polarity=not self.polarity)

    def __str__(self) -> str:
        prefix = "" if self.polarity else "~"
        return f"{prefix}{self.predicate}"


@dataclass(frozen=True)
class DomainTypeSignature:
    """
    Curry–Howard Domain Type Signature tau(D) indexed strictly in canonical [O, J, K, M, P] order.
    Structural well-formedness is audited explicitly via check_well_formed() so ill-typed targets
    can be cleanly rejected by BoundaryRegularizer and PrimeBusACLValidator.
    """

    domain_id: str
    prime_profile: Tuple[float, float, float, float, float]  # [O, J, K, M, P]
    universe_level: int = 0
    depends_on_domains: Tuple[str, ...] = ()
    depends_on_levels: Tuple[int, ...] = ()
    conservation_class: ConservationClass = ConservationClass.DEDUCTIVE_LOGICAL
    constraints: FrozenSet[StructuralConstraint] = frozenset()
    step_budget: int = 64
    min_delta_t: float = 1e-6
    omega_e_ref: float = 0.5

    def __post_init__(self) -> None:
        if not str(self.domain_id).strip():
            raise ValueError("domain_id must be non-empty.")
        if len(self.prime_profile) != 5:
            raise ValueError(f"prime_profile must have 5 entries [O,J,K,M,P]; got {len(self.prime_profile)}")
        prof = tuple(float(x) for x in self.prime_profile)
        if any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in prof):
            raise ValueError(f"prime_profile components must lie in [0, 1]; got {prof}")
        if abs(sum(prof) - 1.0) > 1e-6:
            raise ValueError(f"prime_profile in [O,J,K,M,P] must sum to 1.0; got {sum(prof)}")
        object.__setattr__(self, "prime_profile", prof)

        if not (-1.0 <= float(self.omega_e_ref) <= 1.0):
            raise ValueError(f"omega_e_ref must be in [-1, 1]; got {self.omega_e_ref}")
        object.__setattr__(self, "omega_e_ref", float(self.omega_e_ref))

        if len(self.depends_on_domains) != len(self.depends_on_levels):
            raise ValueError("depends_on_domains and depends_on_levels must have matching lengths.")

    @property
    def profile_dict(self) -> Dict[str, float]:
        return {name: float(val) for name, val in zip(PRIME_ORDER, self.prime_profile)}

    def contradicting_predicates(self) -> FrozenSet[str]:
        seen: Dict[str, bool] = {}
        clashes: List[str] = []
        for c in self.constraints:
            prev = seen.get(c.predicate)
            if prev is not None and prev != c.polarity:
                clashes.append(c.predicate)
            else:
                seen[c.predicate] = c.polarity
        return frozenset(clashes)

    def check_well_formed(self) -> Tuple[bool, Optional[TransportStatus], Tuple[str, ...]]:
        """Validate Curry–Howard well-formedness across P (resource bounds), O (stratification), and J (non-contradiction)."""
        diagnostics: List[str] = []
        status: Optional[TransportStatus] = None

        if (
            isinstance(self.step_budget, bool)
            or not isinstance(self.step_budget, int)
            or self.step_budget <= 0
            or self.step_budget >= MAX_FINITE_STEP_BUDGET
        ):
            status = status or TransportStatus.REJECTED_RESOURCE_BUDGET
            diagnostics.append(
                f"P violation: step_budget={self.step_budget} must be finite in [1, {MAX_FINITE_STEP_BUDGET - 1}]."
            )
        if (not math.isfinite(float(self.min_delta_t))) or float(self.min_delta_t) <= 0.0:
            status = status or TransportStatus.REJECTED_RESOURCE_BUDGET
            diagnostics.append(f"P violation: min_delta_t={self.min_delta_t} must be > 0 and finite.")

        if isinstance(self.universe_level, bool) or not isinstance(self.universe_level, int) or self.universe_level < 0:
            status = status or TransportStatus.REJECTED_UNSTRATIFIED_ORDER
            diagnostics.append(f"O violation: universe_level={self.universe_level} must be an integer >= 0.")
        for dep_dom, dep_lvl in zip(self.depends_on_domains, self.depends_on_levels):
            if dep_dom == self.domain_id:
                status = status or TransportStatus.REJECTED_UNSTRATIFIED_ORDER
                diagnostics.append(f"O violation: self-referential dependency on '{self.domain_id}'.")
            if dep_lvl < 0 or dep_lvl >= self.universe_level:
                status = status or TransportStatus.REJECTED_UNSTRATIFIED_ORDER
                diagnostics.append(
                    f"O violation: dependency '{dep_dom}' at level {dep_lvl} is not strictly below "
                    f"target universe_level={self.universe_level}."
                )

        clashes = self.contradicting_predicates()
        if clashes:
            status = status or TransportStatus.REJECTED_CONTRADICTION_BOTTOM
            diagnostics.append(
                f"J violation: internal contradiction (bottom) on predicates {sorted(clashes)}."
            )

        return (status is None), status, tuple(diagnostics)


@dataclass(frozen=True)
class ProofTerm:
    """Knowledge (K) Verified Proof Term p : tau stored in immutable L0-L3 MCE layers."""

    proof_id: str
    signature: DomainTypeSignature
    reference_domain: ReferenceDomain
    layer: KnowledgeLayer = KnowledgeLayer.L2_SCIENTIFIC
    verified_caki: float = 0.85
    normalization_steps: int = 1
    morphism_matrix: Optional[np.ndarray] = None
    description: str = ""

    def __post_init__(self) -> None:
        if not str(self.proof_id).strip():
            raise ValueError("proof_id must be non-empty.")
        if self.layer > KnowledgeLayer.L3_CROSS_DOMAIN:
            raise ValueError(f"ProofTerm must reside in immutable L0-L3 archive; got {self.layer.name}.")
        wf_ok, wf_status, wf_msgs = self.signature.check_well_formed()
        if not wf_ok:
            raise ValueError(f"ProofTerm '{self.proof_id}' has ill-formed signature ({wf_status}): {wf_msgs}")
        if not (1 <= int(self.normalization_steps) <= self.signature.step_budget):
            raise ValueError(
                f"normalization_steps={self.normalization_steps} must lie in [1, {self.signature.step_budget}]."
            )
        if not (0.0 <= float(self.verified_caki) < 1.0):
            raise ValueError(f"verified_caki must lie in [0, 1); got {self.verified_caki}.")
        if self.morphism_matrix is not None:
            m = np.asarray(self.morphism_matrix, dtype=np.float64)
            if m.shape != (5, 5) or not np.all(np.isfinite(m)):
                raise ValueError(f"morphism_matrix must be finite (5, 5); got {m.shape}")
            if abs(float(np.linalg.det(m))) <= 1e-9:
                raise ValueError("morphism_matrix M_phi must be invertible (|det| > 1e-9).")
            object.__setattr__(self, "morphism_matrix", m)


@dataclass(frozen=True)
class TransportResult:
    """Result of BoundaryRegularizer Reg_{D_ref -> D_tgt} type-checking and proof transport."""

    status: TransportStatus
    admissible: bool
    epsilon: float
    scalar_cosine: float
    source_proof: Optional[ProofTerm]
    transported_W_D: Optional[np.ndarray]
    transported_k_D: Optional[float]
    matched_constraints: FrozenSet[StructuralConstraint] = field(default_factory=frozenset)
    residual_obligations: FrozenSet[StructuralConstraint] = field(default_factory=frozenset)
    conflicting_constraints: FrozenSet[StructuralConstraint] = field(default_factory=frozenset)
    normalization_steps_used: int = 0
    diagnostics: Tuple[str, ...] = ()


class BoundaryRegularizer:
    """
    Curry–Howard Boundary Regularization Operator Reg_{D_ref -> D_tgt}.
    Replaces raw 5D scalar cosine matching with static stratification (O), non-contradiction
    & conservation checking (J), finite resource verification (P), and graded residual computation (M).
    """

    def __init__(
        self,
        exact_profile_tol: float = 1e-3,
        scalar_collision_cosine_threshold: float = 0.80,
    ) -> None:
        self.exact_profile_tol = float(exact_profile_tol)
        self.scalar_collision_cosine_threshold = float(scalar_collision_cosine_threshold)

    @staticmethod
    def scalar_cosine(p_a: Tuple[float, ...], p_b: Tuple[float, ...]) -> float:
        a = np.asarray(p_a, dtype=np.float64)
        b = np.asarray(p_b, dtype=np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))

    @staticmethod
    def _transport_balance_tensor(ref_proof: ProofTerm) -> np.ndarray:
        w_ref = ref_proof.reference_domain.balance_tensor_W_D
        if ref_proof.morphism_matrix is None:
            return w_ref.copy()
        m = ref_proof.morphism_matrix
        w_tgt = m.T @ w_ref @ m
        return 0.5 * (w_tgt + w_tgt.T)

    def check_and_transport(
        self,
        ref_proof: ProofTerm,
        target_sig: DomainTypeSignature,
        max_epsilon: float = 0.05,
    ) -> TransportResult:
        cos = self.scalar_cosine(ref_proof.signature.prime_profile, target_sig.prime_profile)

        wf_ok, wf_status, wf_msgs = target_sig.check_well_formed()
        if not wf_ok and wf_status is not None:
            return TransportResult(
                status=wf_status,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=cos,
                source_proof=ref_proof,
                transported_W_D=None,
                transported_k_D=None,
                normalization_steps_used=0,
                diagnostics=wf_msgs,
            )

        if ref_proof.normalization_steps > target_sig.step_budget:
            return TransportResult(
                status=TransportStatus.REJECTED_RESOURCE_BUDGET,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=cos,
                source_proof=ref_proof,
                transported_W_D=None,
                transported_k_D=None,
                normalization_steps_used=ref_proof.normalization_steps,
                diagnostics=(
                    f"P violation: ref normalization_steps={ref_proof.normalization_steps} "
                    f"exceeds target step_budget={target_sig.step_budget}.",
                ),
            )

        ref_sig = ref_proof.signature
        cyclic_pair = (
            target_sig.domain_id in ref_sig.depends_on_domains
            and ref_sig.domain_id in target_sig.depends_on_domains
        )
        unstratified_downward = ref_sig.universe_level > target_sig.universe_level
        if cyclic_pair or unstratified_downward:
            return TransportResult(
                status=TransportStatus.REJECTED_UNSTRATIFIED_ORDER,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=cos,
                source_proof=ref_proof,
                transported_W_D=None,
                transported_k_D=None,
                normalization_steps_used=ref_proof.normalization_steps,
                diagnostics=(
                    f"O violation: unstratified transport from {ref_sig.domain_id} (L{ref_sig.universe_level}) "
                    f"to {target_sig.domain_id} (L{target_sig.universe_level}); cyclic={cyclic_pair}.",
                ),
            )

        conflicting = frozenset(c for c in target_sig.constraints if c.negated() in ref_sig.constraints)
        class_mismatch = ref_sig.conservation_class != target_sig.conservation_class
        if conflicting or class_mismatch:
            diags: List[str] = []
            if conflicting:
                diags.append(
                    f"J contradiction: conflicting constraint polarities {[str(c) for c in sorted(conflicting, key=str)]}."
                )
            if class_mismatch:
                diags.append(
                    f"J conservation mismatch: ref={ref_sig.conservation_class.value} != tgt={target_sig.conservation_class.value}."
                )
            if cos >= self.scalar_collision_cosine_threshold:
                status = TransportStatus.REJECTED_SCALAR_COLLISION
                diags.append(
                    f"Scalar collision blocked: 5D cosine={cos:.4f} >= {self.scalar_collision_cosine_threshold:.2f} "
                    "despite incompatible type structure."
                )
            elif conflicting:
                status = TransportStatus.REJECTED_CONTRADICTION_BOTTOM
            else:
                status = TransportStatus.REJECTED_EPSILON_EXCEEDED

            return TransportResult(
                status=status,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=cos,
                source_proof=ref_proof,
                transported_W_D=None,
                transported_k_D=None,
                conflicting_constraints=conflicting,
                normalization_steps_used=ref_proof.normalization_steps,
                diagnostics=tuple(diags),
            )

        matched = frozenset(ref_sig.constraints & target_sig.constraints)
        residuals = frozenset(target_sig.constraints - ref_sig.constraints)
        n_tgt = max(1, len(target_sig.constraints))
        c_deficit = len(residuals) / float(n_tgt)

        p_ref = np.asarray(ref_sig.prime_profile, dtype=np.float64)
        p_tgt = np.asarray(target_sig.prime_profile, dtype=np.float64)
        profile_l2 = float(np.linalg.norm(p_ref - p_tgt) / math.sqrt(2.0))

        if len(residuals) == 0 and profile_l2 <= self.exact_profile_tol:
            epsilon = 0.0
        else:
            epsilon = float(np.clip(0.75 * c_deficit + 0.25 * profile_l2, 1e-6, 1.0))

        if epsilon <= float(max_epsilon):
            w_tgt = self._transport_balance_tensor(ref_proof)
            status = (
                TransportStatus.EXACT_TRANSPORT
                if epsilon == 0.0
                else TransportStatus.GRADED_TRANSPORT
            )
            diag_msg = (
                f"Exact Curry-Howard transport (eps=0.0) from '{ref_proof.proof_id}'."
                if epsilon == 0.0
                else (
                    f"Graded transport (eps={epsilon:.4f} <= {max_epsilon:.4f}) from '{ref_proof.proof_id}' "
                    f"with {len(residuals)} Reg residual obligation(s)."
                )
            )
            return TransportResult(
                status=status,
                admissible=True,
                epsilon=epsilon,
                scalar_cosine=cos,
                source_proof=ref_proof,
                transported_W_D=w_tgt,
                transported_k_D=float(ref_proof.reference_domain.k_D),
                matched_constraints=matched,
                residual_obligations=residuals,
                conflicting_constraints=frozenset(),
                normalization_steps_used=ref_proof.normalization_steps,
                diagnostics=(diag_msg,),
            )

        fail_status = (
            TransportStatus.REJECTED_SCALAR_COLLISION
            if (cos >= 0.85 and c_deficit >= 0.5)
            else TransportStatus.REJECTED_EPSILON_EXCEEDED
        )
        return TransportResult(
            status=fail_status,
            admissible=False,
            epsilon=epsilon,
            scalar_cosine=cos,
            source_proof=ref_proof,
            transported_W_D=None,
            transported_k_D=None,
            matched_constraints=matched,
            residual_obligations=residuals,
            conflicting_constraints=frozenset(),
            normalization_steps_used=ref_proof.normalization_steps,
            diagnostics=(
                f"Graded threshold exceeded: eps={epsilon:.4f} > max_epsilon={max_epsilon:.4f} "
                f"(c_deficit={c_deficit:.3f}, cosine={cos:.4f}).",
            ),
        )
