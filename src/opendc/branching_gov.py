"""
branching_gov.py — Living-Knowledge Branching Engine & P-19/P-20/Theorem D Governor (OpenDC)
==========================================================================================
Refactored from PBI v1.3.0 branching.py onto PBI v2.0.0 8-pillar Consilience v1.4 invariants:
  - Immutable L0-L3 Canonical Anchors + versioned child branches
  - P-20 Capability-Indexed, Co-Existence-Floored Maturity Function alpha_b(CAKI_b)
  - P-19 Co-Existence Conflict-Zone Floor Router (share >= delta_coexist / (1 + delta_coexist))
  - 3-Condition Gödel Phase-Transition Gate
  - Theorem D Creativity-Wisdom Stalemate Resolution (Lemma W)
  - Global CAKI_total strictly < min(1 - k_min, v_inf = 0.8929) across the 8-pillar horizon
  - Supports prototype toggle human_signoff_required=False (default) or True (strict production)
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.consilience_standard import (
    CANONICAL_OP_NAMES,
    ConversationConsilienceSession,
    PromotionReadiness,
)
from pbi_kernel.curry_howard import BoundaryRegularizer, DomainTypeSignature, ProofTerm, TransportResult
from pbi_kernel.fdsa import ReferenceDomain
from pbi_kernel.mce import KnowledgeLayer, MCEObject, MCESearchEngine
from pbi_kernel.primes import PrimeVector


class BranchStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    ACTIVE = "ACTIVE"
    CANONICAL = "CANONICAL"
    SYNTHESIZED = "SYNTHESIZED"
    ARCHIVED = "ARCHIVED"


@dataclass
class KnowledgeBranch:
    branch_id: str
    domain: str
    layer: KnowledgeLayer
    parent_id: Optional[str]
    version: int
    caki: float
    def_omega: float
    c_inf: float
    prime_vector: PrimeVector
    status: BranchStatus = BranchStatus.ACTIVE
    stalemate_cycles: int = 0
    cooldown_remaining: int = 0
    contradiction_with_parent: bool = False
    mce_ids: List[str] = field(default_factory=list)
    summary: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.caki < 1.0):
            raise ValueError(f"Branch CAKI must lie in [0, 1), got {self.caki}")
        if self.def_omega < 0.0 or self.c_inf < 0.0:
            raise ValueError("def_omega and c_inf must be non-negative.")

    @property
    def p_hat_D(self) -> float:
        return self.prime_vector.leontief_compliance()


@dataclass(frozen=True)
class RoutingDecision:
    branch_a_id: str
    branch_b_id: str
    in_conflict_zone: bool
    cost_diff: float
    eps_conflict: float
    share_a: float
    share_b: float
    alpha_a: float
    alpha_b: float
    expected_excess_cost: float
    selected_branch_id: str


@dataclass(frozen=True)
class TheoremDResult:
    triggered: bool
    admitted: bool
    synthesized_branch: Optional[KnowledgeBranch]
    delta_c_ok: bool
    wisdom_ok: bool
    reason: str


@dataclass(frozen=True)
class PromotionDecision:
    approved: bool
    branch_id: str
    from_layer: KnowledgeLayer
    to_layer: KnowledgeLayer
    readiness: PromotionReadiness
    superseded_l3_id: Optional[str] = None
    crystallized_mce_id: Optional[str] = None
    reason: str = ""


@dataclass(frozen=True)
class TypedPromotionAuditResult:
    ready: bool
    consilience_readiness: PromotionReadiness
    transport_result: TransportResult
    structural_blockers: Tuple[str, ...]
    all_blockers: Tuple[str, ...]


def compute_branch_maturity(
    caki_b: float,
    caki_canonical: Optional[float],
    threshold_branch: float = 0.60,
    delta_coexist: float = 0.20,
) -> float:
    """
    P-20 Capability-Indexed, Co-Existence-Floored Maturity Function alpha_b in [delta_coexist, 1.0].
    """
    if not (0.0 < delta_coexist < 1.0):
        raise ValueError("delta_coexist must lie in (0, 1).")
    if caki_canonical is None or caki_canonical <= threshold_branch + 1e-12:
        return float(delta_coexist)
    ratio = (float(caki_b) - float(threshold_branch)) / (float(caki_canonical) - float(threshold_branch))
    clamped = max(0.0, min(1.0, ratio))
    return float(delta_coexist + (1.0 - delta_coexist) * clamped)


class LivingKnowledgePool:
    """
    Manages versioned L0-L4 branches, P-19 conflict-zone routing, P-20 maturity,
    3-condition Gödel phase transitions, and Theorem D Creativity-Wisdom synthesis.
    """

    def __init__(
        self,
        threshold_branch: float = 0.60,
        delta_coexist: float = 0.20,
        lam_L: float = 0.45,
        n_stalemate: int = 500,
        delta_M: float = 0.05,
        k_min: float = 1e-3,
        l3_caki_floor: float = 0.75,
        human_signoff_required: bool = False,
        mce_engine: Optional[MCESearchEngine] = None,
    ) -> None:
        self.threshold_branch = float(threshold_branch)
        self.delta_coexist = float(delta_coexist)
        self.lam_L = float(lam_L)
        self.eps_conflict = 0.05 * self.lam_L
        self.n_stalemate = int(n_stalemate)
        self.delta_M = float(delta_M)
        self.k_min = float(k_min)
        self.l3_caki_floor = float(l3_caki_floor)
        self.human_signoff_required = bool(human_signoff_required)
        self.mce_engine = mce_engine
        self.branches: Dict[str, KnowledgeBranch] = {}
        self.topic_sessions: Dict[str, ConversationConsilienceSession] = {}
        self._lock = threading.RLock()

    def register_canonical(self, branch: KnowledgeBranch) -> None:
        if branch.branch_id in self.branches:
            raise PermissionError(f"Immutable anchor '{branch.branch_id}' already exists; spawn a child branch.")
        branch.status = BranchStatus.CANONICAL
        self.branches[branch.branch_id] = branch

    def create_branch(
        self,
        branch_id: str,
        parent_id: str,
        caki: float,
        def_omega: float,
        c_inf: float,
        prime_vector: PrimeVector,
        layer: Optional[KnowledgeLayer] = None,
        contradiction_with_parent: bool = False,
        summary: str = "",
    ) -> KnowledgeBranch:
        if parent_id not in self.branches:
            raise KeyError(f"Parent branch '{parent_id}' not found.")
        if branch_id in self.branches:
            raise ValueError(f"Branch '{branch_id}' already exists.")
        parent = self.branches[parent_id]
        if caki < self.threshold_branch:
            raise ValueError(
                f"Branch admission requires CAKI >= threshold_branch ({self.threshold_branch}); got {caki}"
            )
        if contradiction_with_parent:
            raise ValueError("Branch admission rejected: global contradiction with parent anchor.")

        child = KnowledgeBranch(
            branch_id=branch_id,
            domain=parent.domain,
            layer=layer if layer is not None else parent.layer,
            parent_id=parent_id,
            version=parent.version + 1,
            caki=caki,
            def_omega=def_omega,
            c_inf=c_inf,
            prime_vector=prime_vector,
            status=BranchStatus.ACTIVE,
            summary=summary,
        )
        self.branches[branch_id] = child
        return child

    def get_canonical_for_domain(self, domain: str) -> Optional[KnowledgeBranch]:
        cands = [b for b in self.branches.values() if b.domain == domain and b.status == BranchStatus.CANONICAL]
        if not cands:
            return None
        return max(cands, key=lambda b: b.caki)

    def branch_maturity(self, branch_id: str) -> float:
        b = self.branches[branch_id]
        canon = self.get_canonical_for_domain(b.domain)
        c_canon = canon.caki if canon is not None else None
        return compute_branch_maturity(
            caki_b=b.caki,
            caki_canonical=c_canon,
            threshold_branch=self.threshold_branch,
            delta_coexist=self.delta_coexist,
        )

    def route_query(
        self,
        branch_a_id: str,
        branch_b_id: str,
        c_inf_a: Optional[float] = None,
        c_inf_b: Optional[float] = None,
        deterministic_pick: bool = True,
    ) -> RoutingDecision:
        ba = self.branches[branch_a_id]
        bb = self.branches[branch_b_id]
        ca = ba.c_inf if c_inf_a is None else float(c_inf_a)
        cb = bb.c_inf if c_inf_b is None else float(c_inf_b)
        diff = abs(ca - cb)

        alpha_a = self.branch_maturity(branch_a_id)
        alpha_b = self.branch_maturity(branch_b_id)

        if diff >= self.eps_conflict:
            in_zone = False
            if ca <= cb:
                share_a, share_b = 1.0, 0.0
                sel = branch_a_id
            else:
                share_a, share_b = 0.0, 1.0
                sel = branch_b_id
            excess = 0.0
        else:
            in_zone = True
            total_alpha = alpha_a + alpha_b
            share_a = alpha_a / total_alpha
            share_b = alpha_b / total_alpha
            ba.stalemate_cycles += 1
            bb.stalemate_cycles += 1
            if ba.cooldown_remaining > 0:
                ba.cooldown_remaining -= 1
            if bb.cooldown_remaining > 0:
                bb.cooldown_remaining -= 1

            min_c = min(ca, cb)
            expected_c = share_a * ca + share_b * cb
            excess = max(0.0, expected_c - min_c)
            sel = branch_a_id if (share_a >= share_b if deterministic_pick else True) else branch_b_id

        return RoutingDecision(
            branch_a_id=branch_a_id,
            branch_b_id=branch_b_id,
            in_conflict_zone=in_zone,
            cost_diff=diff,
            eps_conflict=self.eps_conflict,
            share_a=share_a,
            share_b=share_b,
            alpha_a=alpha_a,
            alpha_b=alpha_b,
            expected_excess_cost=excess,
            selected_branch_id=sel,
        )

    def check_phase_transition(self, branch_id: str, canonical_id: str) -> bool:
        b = self.branches[branch_id]
        c = self.branches[canonical_id]
        return bool(
            (b.caki >= 0.90 * c.caki)
            and (b.def_omega < c.def_omega)
            and (b.c_inf < c.c_inf)
        )

    def get_or_create_topic_session(self, branch_id: str) -> ConversationConsilienceSession:
        with self._lock:
            if branch_id not in self.branches:
                raise KeyError(f"Unknown branch '{branch_id}'.")
            if branch_id not in self.topic_sessions:
                self.topic_sessions[branch_id] = ConversationConsilienceSession(topic_id=branch_id)
            return self.topic_sessions[branch_id]

    def register_topic_delegation(
        self,
        branch_id: str,
        operator_name: str,
        owning_partner: str,
        coverage_score: float = 1.0,
        note: str = "",
    ) -> None:
        with self._lock:
            sess = self.get_or_create_topic_session(branch_id)
            sess.register_delegation(
                operator_name=operator_name,
                owning_partner=owning_partner,
                coverage_score=coverage_score,
                note=note,
            )

    def get_l3_reference_branch(
        self,
        domain: str,
        exclude_branch_id: Optional[str] = None,
    ) -> Optional[KnowledgeBranch]:
        with self._lock:
            cands = [
                b
                for b in self.branches.values()
                if b.domain == domain
                and b.layer == KnowledgeLayer.L3_CROSS_DOMAIN
                and b.status != BranchStatus.ARCHIVED
                and b.branch_id != exclude_branch_id
            ]
            if not cands:
                return None
            return max(cands, key=lambda b: b.caki)

    def update_l4_branch_from_session(
        self,
        branch_id: str,
        session: Optional[ConversationConsilienceSession] = None,
    ) -> KnowledgeBranch:
        with self._lock:
            b = self.branches[branch_id]
            sess = session or self.get_or_create_topic_session(branch_id)
            ev = sess.evaluate(scope="full_11_operators")
            b.caki = float(min(0.999, max(0.0, ev.conversation_caki)))
            b.def_omega = float(max(0.0, 0.02 + 0.12 * (1.0 - ev.mean_coverage) + 0.25 * ev.chi_contra))
            if sess.turns:
                last_t = sess.turns[-1]
                arr = b.prime_vector.to_array()
                arr[0] = float(np.clip(0.5 * arr[0] + 0.5 * last_t.order_score, 0.05, 0.995))
                arr[2] = float(np.clip(0.5 * arr[2] + 0.5 * last_t.knowledge_score, 0.05, 0.995))
                b.prime_vector = PrimeVector.from_array(arr)
            return b

    def evaluate_l4_to_l3_promotion(
        self,
        branch_id: str,
        human_signoff_present: bool = False,
        human_signoff_required: Optional[bool] = None,
    ) -> PromotionDecision:
        eff_req = (
            self.human_signoff_required
            if human_signoff_required is None
            else bool(human_signoff_required)
        )
        with self._lock:
            b = self.branches[branch_id]
            sess = self.get_or_create_topic_session(branch_id)
            ref_l3 = self.get_l3_reference_branch(b.domain, exclude_branch_id=branch_id)
            req_l3_caki = ref_l3.caki if ref_l3 is not None else None
            readiness = sess.check_l4_promotion_readiness(
                l3_reference_caki=req_l3_caki,
                l3_caki_floor=self.l3_caki_floor,
                branch_caki=b.caki,
                branch_def_omega=b.def_omega,
                human_signoff_present=human_signoff_present,
                human_signoff_required=eff_req,
            )
            reason = (
                "All 11/11 operators fulfilled, Phi_comp certified, L4 CAKI > L3 CAKI, and sign-off policy satisfied."
                if readiness.ready
                else "Promotion blocked: " + " | ".join(readiness.blockers)
            )
            return PromotionDecision(
                approved=readiness.ready,
                branch_id=branch_id,
                from_layer=b.layer,
                to_layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                readiness=readiness,
                superseded_l3_id=ref_l3.branch_id if ref_l3 is not None else None,
                crystallized_mce_id=None,
                reason=reason,
            )

    def evaluate_l4_to_l3_promotion_with_reg(
        self,
        branch_id: str,
        candidate_sig: DomainTypeSignature,
        target_l3_sig: DomainTypeSignature,
        human_signoff_present: bool = False,
        human_signoff_required: Optional[bool] = None,
        regularizer: Optional[BoundaryRegularizer] = None,
    ) -> TypedPromotionAuditResult:
        eff_req = (
            self.human_signoff_required
            if human_signoff_required is None
            else bool(human_signoff_required)
        )
        with self._lock:
            b = self.branches[branch_id]
            sess = self.get_or_create_topic_session(branch_id)
            ref_l3 = self.get_l3_reference_branch(b.domain, exclude_branch_id=branch_id)
            req_l3_caki = ref_l3.caki if ref_l3 is not None else None

            readiness = sess.check_l4_promotion_readiness(
                l3_reference_caki=req_l3_caki,
                l3_caki_floor=self.l3_caki_floor,
                branch_caki=b.caki,
                branch_def_omega=b.def_omega,
                human_signoff_present=human_signoff_present,
                human_signoff_required=eff_req,
            )
            reg = regularizer or BoundaryRegularizer()
            structural_blockers: List[str] = []

            wf_ok, wf_status, wf_msgs = candidate_sig.check_well_formed()
            if not wf_ok:
                structural_blockers.append(
                    f"Candidate L4 signature ill-formed ({wf_status.value if wf_status else 'INVALID'}): "
                    + "; ".join(wf_msgs)
                )
            tgt_wf_ok, tgt_status, tgt_msgs = target_l3_sig.check_well_formed()
            if not tgt_wf_ok:
                structural_blockers.append(
                    f"Target L3 signature ill-formed ({tgt_status.value if tgt_status else 'INVALID'}): "
                    + "; ".join(tgt_msgs)
                )

            if wf_ok:
                cand_dom = ReferenceDomain(
                    name=candidate_sig.domain_id,
                    profile=candidate_sig.prime_profile,
                    k_D=0.42,
                    omega_e_ref=candidate_sig.omega_e_ref,
                    description="Candidate L4 promotion term",
                )
                cand_proof = ProofTerm(
                    proof_id=f"cand_{candidate_sig.domain_id}",
                    signature=candidate_sig,
                    reference_domain=cand_dom,
                    layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                    verified_caki=min(0.99, max(0.0, readiness.l4_caki)),
                    normalization_steps=1,
                )
                transport_res = reg.check_and_transport(cand_proof, target_l3_sig, max_epsilon=0.05)
            else:
                from opendc.hf_mask.inner_token_mask import DefaultReferenceProofLookup

                transport_res = DefaultReferenceProofLookup().query_best_transport(
                    target_l3_sig, max_epsilon=0.05, regularizer=reg
                )

            if candidate_sig.conservation_class != target_l3_sig.conservation_class:
                structural_blockers.append(
                    f"Conservation class mismatch: candidate={candidate_sig.conservation_class.value} "
                    f"!= target={target_l3_sig.conservation_class.value}."
                )
            conflicting = frozenset(c for c in target_l3_sig.constraints if c.negated() in candidate_sig.constraints)
            if conflicting:
                structural_blockers.append(
                    f"Polarity contradiction between L4 candidate and L3 target: {[str(c) for c in sorted(conflicting, key=str)]}."
                )
            unresolved = frozenset(target_l3_sig.constraints - candidate_sig.constraints)
            if unresolved:
                structural_blockers.append(
                    f"Unresolved Reg residual obligations for L3 promotion: {sorted(str(c) for c in unresolved)}."
                )
            if not transport_res.admissible and not structural_blockers:
                structural_blockers.append(
                    f"Reg transport failed ({transport_res.status.value}, eps={transport_res.epsilon:.4f})."
                )

            all_blockers = tuple(list(readiness.blockers) + structural_blockers)
            return TypedPromotionAuditResult(
                ready=bool(readiness.ready and len(structural_blockers) == 0),
                consilience_readiness=readiness,
                transport_result=transport_res,
                structural_blockers=tuple(structural_blockers),
                all_blockers=all_blockers,
            )

    def promote_branch(
        self,
        branch_id: str,
        target_layer: Optional[KnowledgeLayer] = None,
        human_signoff_present: bool = False,
        human_signoff_required: Optional[bool] = None,
        mce_coord: Optional[np.ndarray] = None,
    ) -> bool:
        with self._lock:
            b = self.branches[branch_id]
            if b.layer == KnowledgeLayer.L4_USER_BRANCH and (
                target_layer is None or target_layer <= KnowledgeLayer.L3_CROSS_DOMAIN
            ):
                dec = self.evaluate_l4_to_l3_promotion(
                    branch_id,
                    human_signoff_present=human_signoff_present,
                    human_signoff_required=human_signoff_required,
                )
                if not dec.approved:
                    return False

                if dec.superseded_l3_id is not None and dec.superseded_l3_id in self.branches:
                    self.branches[dec.superseded_l3_id].status = BranchStatus.ARCHIVED

                b.layer = target_layer if target_layer is not None else KnowledgeLayer.L3_CROSS_DOMAIN
                b.status = BranchStatus.CANONICAL

                if self.mce_engine is not None:
                    mce_id = f"l3_{b.branch_id}"
                    coord = (
                        np.asarray(mce_coord, dtype=np.float64)
                        if mce_coord is not None
                        else b.prime_vector.to_array()
                    )
                    sess = self.topic_sessions.get(branch_id)
                    summary_txt = b.summary or (
                        f"Promoted L3 anchor for domain '{b.domain}' ({b.branch_id}); "
                        f"fulfilled {len(CANONICAL_OP_NAMES)}/11 Q_omega, CAKI={b.caki:.4f}."
                    )
                    if sess is not None and sess.turns:
                        summary_txt += " Anchors: " + " | ".join(t.response_text[:80] for t in sess.turns[-3:])
                    obj = MCEObject(
                        mce_id=mce_id,
                        layer=b.layer,
                        domain=b.domain,
                        coord=coord,
                        mass=max(1.0, float(dec.readiness.fulfilled_count)),
                        complexity=float(len(CANONICAL_OP_NAMES)),
                        prime_vector=b.prime_vector,
                        def_omega=b.def_omega,
                        caki=b.caki,
                        verified_external=True,
                        content=summary_txt,
                        metadata={
                            "promoted_from_layer": "L4_USER_BRANCH",
                            "superseded_l3_id": dec.superseded_l3_id,
                            "u_strict": dec.readiness.u_strict,
                        },
                    )
                    self.mce_engine.register(obj)
                    if mce_id not in b.mce_ids:
                        b.mce_ids.append(mce_id)
                return True

            canon = self.get_canonical_for_domain(b.domain)
            if target_layer is not None and target_layer < b.layer:
                if b.caki >= 0.72 and b.def_omega <= 0.10:
                    b.layer = target_layer
            if canon is None:
                if b.caki >= 0.72:
                    b.status = BranchStatus.CANONICAL
                    return True
                return False
            if self.check_phase_transition(branch_id, canon.branch_id):
                canon.status = BranchStatus.ARCHIVED
                b.status = BranchStatus.CANONICAL
                return True
            return False

    def attempt_theorem_d_synthesis(
        self,
        branch_a_id: str,
        branch_b_id: str,
        synthesized_id: str,
        synthesizer_fn: Optional[Callable[[KnowledgeBranch, KnowledgeBranch], KnowledgeBranch]] = None,
        cooldown_steps: int = 25,
    ) -> TheoremDResult:
        ba = self.branches[branch_a_id]
        bb = self.branches[branch_b_id]
        if min(ba.stalemate_cycles, bb.stalemate_cycles) < self.n_stalemate:
            return TheoremDResult(
                triggered=False,
                admitted=False,
                synthesized_branch=None,
                delta_c_ok=False,
                wisdom_ok=False,
                reason="Stalemate threshold not yet reached.",
            )
        if ba.cooldown_remaining > 0 or bb.cooldown_remaining > 0:
            return TheoremDResult(
                triggered=False,
                admitted=False,
                synthesized_branch=None,
                delta_c_ok=False,
                wisdom_ok=False,
                reason="Mercy cooldown active.",
            )

        if synthesizer_fn is not None:
            cand = synthesizer_fn(ba, bb)
        else:
            pa = ba.prime_vector.to_array()
            pb = bb.prime_vector.to_array()
            merged_p = np.minimum(0.995, np.maximum(pa, pb) + 0.02 * (1.0 - np.maximum(pa, pb)))
            pv = PrimeVector.from_array(merged_p)
            cand_c_inf = min(ba.c_inf, bb.c_inf) * 0.85
            cand = KnowledgeBranch(
                branch_id=synthesized_id,
                domain=ba.domain,
                layer=min(ba.layer, bb.layer),
                parent_id=ba.branch_id,
                version=max(ba.version, bb.version) + 1,
                caki=min(0.999, max(ba.caki, bb.caki) + 0.04 * (1.0 - max(ba.caki, bb.caki))),
                def_omega=min(ba.def_omega, bb.def_omega) * 0.70,
                c_inf=cand_c_inf,
                prime_vector=pv,
                status=BranchStatus.SYNTHESIZED,
                summary=f"Theorem D synthesis of {ba.branch_id} + {bb.branch_id}",
            )

        delta_c_ok = (cand.c_inf - min(ba.c_inf, bb.c_inf)) <= self.delta_M
        wisdom_ok = (cand.p_hat_D >= max(ba.p_hat_D, bb.p_hat_D)) and (cand.c_inf < min(ba.c_inf, bb.c_inf))

        if delta_c_ok and wisdom_ok:
            cand.status = BranchStatus.SYNTHESIZED
            self.branches[cand.branch_id] = cand
            ba.stalemate_cycles = 0
            bb.stalemate_cycles = 0
            return TheoremDResult(
                triggered=True,
                admitted=True,
                synthesized_branch=cand,
                delta_c_ok=True,
                wisdom_ok=True,
                reason="Theorem D synthesis admitted under Lemma W.",
            )

        ba.cooldown_remaining = cooldown_steps
        bb.cooldown_remaining = cooldown_steps
        return TheoremDResult(
            triggered=True,
            admitted=False,
            synthesized_branch=cand,
            delta_c_ok=delta_c_ok,
            wisdom_ok=wisdom_ok,
            reason="Synthesis failed Lemma W / delta_M gate; Mercy cooldown applied.",
        )

    def compute_total_caki(self) -> float:
        """
        Aggregate library CAKI_total strictly bounded below min(1 - k_min, v_inf = 0.8929).
        """
        active = [b for b in self.branches.values() if b.status != BranchStatus.ARCHIVED]
        if not active:
            return 0.0
        weights: List[float] = []
        terms: List[float] = []
        for b in active:
            if b.status == BranchStatus.CANONICAL:
                weights.append(1.0)
                terms.append(b.caki)
            else:
                alpha_b = self.branch_maturity(b.branch_id)
                weights.append(alpha_b)
                terms.append(b.caki * alpha_b)
        w_sum = sum(weights)
        total = sum(w * t for w, t in zip(weights, terms)) / max(w_sum, 1e-12)
        ceiling = min(1.0 - self.k_min, DEFAULT_V_INF_8) - 1e-9
        return float(min(total, ceiling))


class BranchingGovernor:
    """OpenDC governor facade wrapping LivingKnowledgePool."""

    def __init__(
        self,
        pool: Optional[LivingKnowledgePool] = None,
        human_signoff_required: bool = False,
    ) -> None:
        self.pool = pool or LivingKnowledgePool(human_signoff_required=human_signoff_required)

    def resolve_p19_conflict(
        self,
        branch_a_id: str,
        branch_b_id: str,
        synthesized_id: str,
        synthesizer_fn: Optional[Callable[[KnowledgeBranch, KnowledgeBranch], KnowledgeBranch]] = None,
    ) -> TheoremDResult:
        return self.pool.attempt_theorem_d_synthesis(
            branch_a_id=branch_a_id,
            branch_b_id=branch_b_id,
            synthesized_id=synthesized_id,
            synthesizer_fn=synthesizer_fn,
        )

    def evaluate_promotion(
        self,
        branch_id: str,
        human_signoff_present: bool = False,
        human_signoff_required: Optional[bool] = None,
    ) -> PromotionDecision:
        return self.pool.evaluate_l4_to_l3_promotion(
            branch_id=branch_id,
            human_signoff_present=human_signoff_present,
            human_signoff_required=human_signoff_required,
        )

    def compute_global_caki(self) -> float:
        return self.pool.compute_total_caki()
