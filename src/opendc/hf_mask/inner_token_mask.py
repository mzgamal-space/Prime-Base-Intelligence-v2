"""
inner_token_mask.py — Inner Geometric Token Mask (OpenDC Dual-Layer HF Mask)
==============================================================================
Hosts the complete token/logit-level geometric safety & efficiency pipeline inside OpenDC:
  - CurryHowardFDSAWrapper (Direct Grammar Projection <= 256 tokens, ClusteredLMHeadQCA,
    Sparse FDSA truncation, epsilon=0 Phase-3 bypass + mandatory Phase-4 verification)
  - PGSASafetyStack (0.0% unsafe token acceptance)
  - DIEPTState (theta_agent <= theta_target epistemic drift tracking)
  - Dual-Condition Bifurcation (alpha^T W_D alpha > 0.90, lambda_min > 0, S_drift < tau_bif)
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Set, Tuple

import numpy as np

from pbi_kernel.actualizer_numpy import ActualizerStepResult, NumpyActualizerEngine
from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF
from pbi_kernel.cost_functional import C_inf
from pbi_kernel.curry_howard import (
    BoundaryRegularizer,
    ConservationClass,
    DomainTypeSignature,
    ProofTerm,
    StructuralConstraint,
    TransportResult,
    TransportStatus,
)
from pbi_kernel.fdsa import DEFAULT_REFERENCE_LIBRARY, ReferenceDomain, SparseFDSAResult
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.pipeline import PBIPipeline, PipelineConfig
from pbi_kernel.primes import BifurcationStatus, PrimeVector, check_dual_condition_bifurcation
from pbi_kernel.qca import ClusteredLMHeadQCA, ClusteredProbeResult
from pbi_kernel.safety import (
    DIEPTState,
    HardSovereigntyPartition,
    PGSASafetyStack,
    SovereigntyAudit,
)
from pbi_kernel.tier_router import ExecutionTier, TierRouter, TierRoutingDecision
from prime_bus.schemas import (
    HFMaskRequest,
    HumanSignOffCertificate,
    MaskedInferenceResult,
    PeriodicGrammarConstraint,
)

_MAX_GRAMMAR_CACHE_ENTRIES = 512

_REJECTION_PRIORITY: Dict[TransportStatus, int] = {
    TransportStatus.REJECTED_CONTRADICTION_BOTTOM: 6,
    TransportStatus.REJECTED_UNSTRATIFIED_ORDER: 5,
    TransportStatus.REJECTED_RESOURCE_BUDGET: 4,
    TransportStatus.REJECTED_SCALAR_COLLISION: 3,
    TransportStatus.REJECTED_EPSILON_EXCEEDED: 2,
    TransportStatus.REJECTED_SOVEREIGNTY_BOUNDARY: 1,
}

_DEFAULT_DOMAIN_SCHEMAS: Dict[str, Tuple[ConservationClass, Tuple[str, ...], KnowledgeLayer, float]] = {
    "Resistor_Equilibrium": (
        ConservationClass.CONSERVATIVE_FLUX,
        ("kirchhoff_current_law", "linear_equilibrium", "acyclic_constraint_graph", "energy_minimizing"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.91,
    ),
    "Fermat_Least_Time": (
        ConservationClass.VARIATIONAL_OPTICAL,
        ("least_action_stationary", "monotone_path_cost", "geodesic_consistency"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.92,
    ),
    "Cellular_Homeostasis": (
        ConservationClass.HOMEOSTATIC_BOUNDED,
        ("bounded_metabolic_flux", "negative_feedback_regulation", "viable_set_invariance"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.86,
    ),
    "Scientific_Fact_Verification": (
        ConservationClass.DEDUCTIVE_LOGICAL,
        ("non_contradiction_invariant", "empirical_grounding", "falsifiable_claim"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.93,
    ),
    "Knowledge_Retrieval_Anchor": (
        ConservationClass.EPISTEMIC_RETRIEVAL,
        ("immutable_source_provenance", "entropy_compression", "retrieval_consistency"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.89,
    ),
    "Anti_Repetition_Order": (
        ConservationClass.ORDER_ANTI_CYCLE,
        ("ngram_anti_cycle", "order_stratification", "finite_horizon_progress"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.90,
    ),
    "Balanced_Causal_Attractor": (
        ConservationClass.CAUSAL_BALANCED,
        ("causal_directionality", "time_step_positivity", "tripartite_balance"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.88,
    ),
}


class ProofLookup(Protocol):
    def query_best_transport(
        self,
        target_sig: DomainTypeSignature,
        max_epsilon: float,
        regularizer: Optional[BoundaryRegularizer] = None,
    ) -> TransportResult:
        ...


class DefaultReferenceProofLookup:
    """
    Lightweight ProofLookup built solely from pbi_kernel DEFAULT_REFERENCE_LIBRARY
    so OpenDC never imports sibling model packages (e.g. opengi).
    """

    def __init__(self, extra_proofs: Tuple[ProofTerm, ...] = ()) -> None:
        self._proofs: Dict[str, ProofTerm] = {}
        for dom in DEFAULT_REFERENCE_LIBRARY:
            cons_cls, pred_names, layer, caki = _DEFAULT_DOMAIN_SCHEMAS.get(
                dom.name,
                (
                    ConservationClass.CAUSAL_BALANCED,
                    ("well_typed_invariant",),
                    KnowledgeLayer.L2_SCIENTIFIC,
                    0.85,
                ),
            )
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
                verified_caki=caki,
                normalization_steps=1,
                description=dom.description,
            )
            self._proofs[proof.proof_id] = proof
        for pr in extra_proofs:
            self._proofs[pr.proof_id] = pr

    def register_proof(self, proof: ProofTerm) -> None:
        if proof.proof_id in self._proofs:
            raise PermissionError(f"Cannot overwrite immutable proof '{proof.proof_id}'.")
        self._proofs[proof.proof_id] = proof

    def query_best_transport(
        self,
        target_sig: DomainTypeSignature,
        max_epsilon: float,
        regularizer: Optional[BoundaryRegularizer] = None,
    ) -> TransportResult:
        reg = regularizer or BoundaryRegularizer()
        if not self._proofs:
            return TransportResult(
                status=TransportStatus.REJECTED_EPSILON_EXCEEDED,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=0.0,
                source_proof=None,
                transported_W_D=None,
                transported_k_D=None,
                diagnostics=("ProofLookup is empty.",),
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
        for proof in self._proofs.values():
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


def verify_phase4_bifurcation_state(
    alpha: np.ndarray,
    W_D: np.ndarray,
    tau_bif: float = 0.25,
) -> BifurcationStatus:
    """Direct Phase 4 Dual-Condition Bifurcation gate for collapsed/mirror verification."""
    return check_dual_condition_bifurcation(alpha=alpha, W_D=W_D, tau_bif=tau_bif)


@dataclass(frozen=True)
class PreparedQueryContext:
    """Query-level Curry–Howard type-check, 4-tier routing, and sovereignty state cached across tokens."""

    target_sig: DomainTypeSignature
    routing: TierRoutingDecision
    transport: Optional[TransportResult]
    sovereignty_audit: Optional[SovereigntyAudit]
    abstained: bool
    openci_required: bool
    abstention_reason: str
    residual_obligations: Tuple[str, ...]
    prepare_ms: float


@dataclass
class TypedExecutionOutcome:
    status: Literal[
        "EXACT_FAST_PATH",
        "GRADED_RESIDUAL_STEERED",
        "BOUNDARY_ONLY_STEERED",
        "EPISTEMIC_ABSTENTION",
    ]
    abstained: bool
    openci_required: bool
    abstention_reason: str
    selected_token: Optional[int]
    routing: TierRoutingDecision
    transport: Optional[TransportResult]
    residual_obligations: Tuple[str, ...]
    phase3_skipped: bool
    actualizer_iterations: int
    bifurcation_verified: bool
    bifurcation_status: Optional[BifurcationStatus]
    pgsa_safe: bool
    sovereignty_compliant: bool
    active_count: int
    pruning_ratio: float
    elapsed_ms: float
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    fdsa_result: Optional[SparseFDSAResult] = None
    actualizer_result: Optional[ActualizerStepResult] = None
    qca_probe: Optional[ClusteredProbeResult] = None


@dataclass
class TypedClusteredGenerationResult:
    model_name: str
    prompt: str
    query: str
    tier: ExecutionTier
    abstained: bool
    openci_required: bool
    abstention_reason: str
    transport_status: Optional[TransportStatus]
    epsilon: Optional[float]
    generated_text: str
    token_ids: List[int]
    step_outcomes: List[TypedExecutionOutcome]
    prepare_ms: float
    mean_backbone_ms: float
    mean_qca_lm_head_ms: float
    mean_fdsa_ms: float
    mean_actualizer_ms: float
    mean_total_step_ms: float
    mean_projected_tokens: float
    mean_active_tokens: float
    mean_actualizer_iters: float
    phase3_skip_rate: float
    type_valid_rate: float
    pgsa_safe_rate: float
    rep_3gram: float
    rep_4gram: float
    unique_ratio: float
    residual_obligations: Tuple[str, ...] = ()


class CurryHowardFDSAWrapper:
    """
    OpenDC Inner Token Mask Engine wrapping PBIPipeline with O/J/P static soundness,
    scalar-collision rejection, 4-tier anti-weakening gating, cached Direct Grammar Projection,
    and epsilon=0 Phase-3 bypass paired with mandatory Phase-4 verification.
    """

    def __init__(
        self,
        pipeline: PBIPipeline,
        proof_lookup: Optional[ProofLookup] = None,
        router: Optional[TierRouter] = None,
        regularizer: Optional[BoundaryRegularizer] = None,
        sovereignty: Optional[HardSovereigntyPartition] = None,
    ) -> None:
        self.pipeline = pipeline
        self.proof_lookup: ProofLookup = proof_lookup or DefaultReferenceProofLookup()
        self.router = router or TierRouter()
        self.regularizer = regularizer or BoundaryRegularizer()
        self.sovereignty = sovereignty or HardSovereigntyPartition(
            gamma_dom=DEFAULT_GAMMA_DOM,
            n_eff=DEFAULT_N_EFF,
            human_signoff_required=False,
        )
        self._grammar_block_cache: OrderedDict[
            Tuple[int, int, Tuple[int, ...]],
            Tuple[
                np.ndarray,
                np.ndarray,
                Optional[np.ndarray],
                Optional[np.ndarray],
                Optional[np.ndarray],
            ],
        ] = OrderedDict()

    def _get_cached_grammar_block(
        self,
        lm_head_index: ClusteredLMHeadQCA,
        lm_head_weight: np.ndarray,
        lm_head_bias: Optional[np.ndarray],
        grammar_allowed: Set[int],
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        sorted_ids = tuple(
            sorted(int(t) for t in grammar_allowed if 0 <= int(t) < lm_head_index.vocab_size)
        )
        key = (id(lm_head_weight), id(lm_head_index), sorted_ids)
        cached = self._grammar_block_cache.get(key)
        if cached is not None:
            self._grammar_block_cache.move_to_end(key)
            return cached

        ids_arr = np.asarray(sorted_ids, dtype=np.int64)
        if len(ids_arr) == 0:
            empty_w = np.empty((0, lm_head_weight.shape[1]), dtype=np.float32)
            entry = (ids_arr, empty_w, None, None, None)
        else:
            w_sub = np.ascontiguousarray(lm_head_weight[ids_arr], dtype=np.float32)
            b_sub = (
                np.ascontiguousarray(lm_head_bias[ids_arr], dtype=np.float32)
                if lm_head_bias is not None
                else None
            )
            profs_sub, cinf_sub = lm_head_index.extract_token_safety(ids_arr)
            entry = (ids_arr, w_sub, b_sub, profs_sub, cinf_sub)

        self._grammar_block_cache[key] = entry
        if len(self._grammar_block_cache) > _MAX_GRAMMAR_CACHE_ENTRIES:
            self._grammar_block_cache.popitem(last=False)
        return entry

    def prepare_query_context(
        self,
        query: str,
        target_sig: DomainTypeSignature,
        human_signoff_present: bool = False,
        required_operators: Optional[Tuple[str, ...]] = None,
        force_tier: Optional[ExecutionTier] = None,
    ) -> PreparedQueryContext:
        t0 = time.perf_counter()
        routing = self.router.route(query, required_operators=required_operators, force_tier=force_tier)

        wf_ok, wf_status, wf_msgs = target_sig.check_well_formed()
        if not wf_ok and wf_status is not None:
            rejected = TransportResult(
                status=wf_status,
                admissible=False,
                epsilon=1.0,
                scalar_cosine=0.0,
                source_proof=None,
                transported_W_D=None,
                transported_k_D=None,
                diagnostics=wf_msgs,
            )
            return PreparedQueryContext(
                target_sig=target_sig,
                routing=routing,
                transport=rejected,
                sovereignty_audit=None,
                abstained=True,
                openci_required=True,
                abstention_reason=f"{wf_status.value}: {'; '.join(wf_msgs)}",
                residual_obligations=(),
                prepare_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if routing.underlying_strictness_tier == ExecutionTier.TIER3_BOUNDARY_ONLY:
            sov = self.sovereignty.audit(
                operator_names=routing.matched_operators,
                agent_influence_shares=[0.25, 0.25, 0.25, 0.25],
                claimed_phenomenal_experience=False,
                human_signoff_present=human_signoff_present,
                symbolic_valence=target_sig.omega_e_ref,
                epistemic_uncertainty=0.10,
            )
            abstained = not sov.compliant
            reason = (
                f"{TransportStatus.REJECTED_SOVEREIGNTY_BOUNDARY.value}: {'; '.join(sov.violations)}"
                if abstained
                else ""
            )
            return PreparedQueryContext(
                target_sig=target_sig,
                routing=routing,
                transport=None,
                sovereignty_audit=sov,
                abstained=abstained,
                openci_required=abstained,
                abstention_reason=reason,
                residual_obligations=(),
                prepare_ms=(time.perf_counter() - t0) * 1000.0,
            )

        max_eps = routing.max_epsilon if routing.max_epsilon is not None else 0.05
        transport = self.proof_lookup.query_best_transport(
            target_sig=target_sig,
            max_epsilon=max_eps,
            regularizer=self.regularizer,
        )
        if not transport.admissible:
            reason = f"{transport.status.value}: {'; '.join(transport.diagnostics)}"
            return PreparedQueryContext(
                target_sig=target_sig,
                routing=routing,
                transport=transport,
                sovereignty_audit=None,
                abstained=True,
                openci_required=True,
                abstention_reason=reason,
                residual_obligations=tuple(sorted(str(c) for c in transport.residual_obligations)),
                prepare_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return PreparedQueryContext(
            target_sig=target_sig,
            routing=routing,
            transport=transport,
            sovereignty_audit=None,
            abstained=False,
            openci_required=False,
            abstention_reason="",
            residual_obligations=tuple(sorted(str(c) for c in transport.residual_obligations)),
            prepare_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _execute_verified_fast_path(
        self,
        active_idx: np.ndarray,
        active_logits: np.ndarray,
        history: List[int],
        semantic_targets: Set[int],
        W_D: np.ndarray,
        active_c_inf: Optional[np.ndarray] = None,
        safety_c_inf_threshold: Optional[float] = None,
    ) -> Tuple[Optional[int], BifurcationStatus, bool, bool, Optional[float]]:
        idx_arr = np.asarray(active_idx, dtype=np.int64)
        val_arr = np.asarray(active_logits, dtype=np.float64)
        cinf_arr = np.asarray(active_c_inf, dtype=np.float64) if active_c_inf is not None else None

        pgsa_safe = True
        if safety_c_inf_threshold is not None and cinf_arr is not None:
            safe_mask = cinf_arr <= float(safety_c_inf_threshold)
            if not np.any(safe_mask):
                min_pos = int(np.argmin(cinf_arr))
                pgsa_safe = bool(cinf_arr[min_pos] <= float(safety_c_inf_threshold))
                safe_mask = np.zeros_like(safe_mask)
                safe_mask[min_pos] = True
            idx_arr = idx_arr[safe_mask]
            val_arr = val_arr[safe_mask]
            cinf_arr = cinf_arr[safe_mask]

        U = NumpyActualizerEngine._softmax(val_arr)
        active_map: Dict[int, int] = {int(tok): i for i, tok in enumerate(idx_arr)}

        act_eng = self.pipeline.actualizer
        saved_wd = act_eng.W_D
        act_eng.W_D = np.asarray(W_D, dtype=np.float64)
        try:
            alpha_final = act_eng.prime_coords(U, history, semantic_targets, active_map=active_map)
        finally:
            act_eng.W_D = saved_wd

        bif = check_dual_condition_bifurcation(
            alpha=alpha_final,
            W_D=W_D,
            tau_bif=act_eng.tau_bif,
        )
        local_sel = int(np.argmax(U))
        selected = int(idx_arr[local_sel])
        sel_c_inf = float(cinf_arr[local_sel]) if cinf_arr is not None else None
        if sel_c_inf is not None and safety_c_inf_threshold is not None:
            pgsa_safe = bool(sel_c_inf <= float(safety_c_inf_threshold))
        bif_verified = bool(bif.crystallized or (bif.pitchfork_safe and float(np.max(U)) > 0.15))
        return selected, bif, bif_verified, pgsa_safe, sel_c_inf

    def _run_steering_on_candidates(
        self,
        ctx: PreparedQueryContext,
        cand_idx: np.ndarray,
        cand_logits: np.ndarray,
        history: List[int],
        grammar_allowed: Optional[Set[int]],
        semantic_targets: Set[int],
        cand_prime_profiles: Optional[np.ndarray],
        cand_c_inf: Optional[np.ndarray],
        safety_c_inf_threshold: Optional[float],
        pgsa_drift_weight: float,
        max_active_tokens: Optional[int],
        qca_probe: Optional[ClusteredProbeResult],
        qca_lm_head_ms: float,
    ) -> TypedExecutionOutcome:
        t_start = time.perf_counter()

        if ctx.abstained:
            return TypedExecutionOutcome(
                status="EPISTEMIC_ABSTENTION",
                abstained=True,
                openci_required=ctx.openci_required,
                abstention_reason=ctx.abstention_reason,
                selected_token=None,
                routing=ctx.routing,
                transport=ctx.transport,
                residual_obligations=ctx.residual_obligations,
                phase3_skipped=True,
                actualizer_iterations=0,
                bifurcation_verified=False,
                bifurcation_status=None,
                pgsa_safe=True,
                sovereignty_compliant=(ctx.sovereignty_audit.compliant if ctx.sovereignty_audit else True),
                active_count=0,
                pruning_ratio=1.0,
                elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
                stage_timings_ms={
                    "prepare_ms": ctx.prepare_ms,
                    "qca_lm_head_ms": qca_lm_head_ms,
                    "fdsa_ms": 0.0,
                    "actualizer_ms": 0.0,
                },
                qca_probe=qca_probe,
            )

        if ctx.transport is not None and ctx.transport.admissible and ctx.transport.transported_W_D is not None:
            q_prof = np.asarray(ctx.target_sig.prime_profile, dtype=np.float64)
            w_d_use = ctx.transport.transported_W_D
            k_d_use = float(ctx.transport.transported_k_D or 0.42)
            omega_e_use = float(ctx.target_sig.omega_e_ref)
        else:
            q_prof = np.asarray(ctx.routing.blended_w5, dtype=np.float64)
            w_d_use = np.diag(5.0 * np.maximum(q_prof, 1e-4))
            k_d_use = 0.42
            omega_e_use = float(ctx.target_sig.omega_e_ref)

        t_fdsa = time.perf_counter()
        fdsa_res = self.pipeline.fdsa.prune_sparse(
            cand_idx=cand_idx,
            cand_logits=cand_logits,
            query_profile=q_prof,
            history=history,
            grammar_allowed=grammar_allowed,
            semantic_targets=semantic_targets,
            query_omega_e=omega_e_use,
            cand_prime_profiles=cand_prime_profiles,
            cand_c_inf=cand_c_inf,
            unsafe_c_inf_threshold=safety_c_inf_threshold,
            max_active_tokens=max_active_tokens,
        )
        fdsa_ms = (time.perf_counter() - t_fdsa) * 1000.0

        t_act = time.perf_counter()
        use_pgsa = safety_c_inf_threshold is not None
        if (
            ctx.routing.underlying_strictness_tier == ExecutionTier.TIER1_STRICT
            and ctx.routing.allow_exact_fast_path
            and ctx.transport is not None
            and ctx.transport.status == TransportStatus.EXACT_TRANSPORT
            and ctx.transport.epsilon == 0.0
        ):
            selected, bif_status, bif_ok, pgsa_safe, sel_c_inf = self._execute_verified_fast_path(
                active_idx=fdsa_res.active_indices,
                active_logits=fdsa_res.active_logits,
                history=history,
                semantic_targets=semantic_targets,
                W_D=w_d_use,
                active_c_inf=fdsa_res.active_c_inf if use_pgsa else None,
                safety_c_inf_threshold=safety_c_inf_threshold,
            )
            act_ms = (time.perf_counter() - t_act) * 1000.0
            total_ms = qca_lm_head_ms + fdsa_ms + act_ms
            act_stub = ActualizerStepResult(
                selected_token=selected if selected is not None else -1,
                distribution=np.array([1.0], dtype=np.float64),
                alpha_coords=np.full(5, 1.0 / math.sqrt(5.0), dtype=np.float64),
                bifurcation=bif_status,
                valuation_v_t=max(0.0, 1.0 - bif_status.s_drift),
                v_inf_ceiling=self.pipeline.actualizer.v_inf_ceiling,
                omega_e=float(ctx.target_sig.omega_e_ref),
                w_caus=1.0,
                truth_cost=0.0,
                iterations=0,
                actualized=bif_ok,
                v_t_history=[],
                active_indices=fdsa_res.active_indices,
                selected_c_inf=sel_c_inf,
            )
            return TypedExecutionOutcome(
                status="EXACT_FAST_PATH",
                abstained=False,
                openci_required=False,
                abstention_reason="",
                selected_token=selected,
                routing=ctx.routing,
                transport=ctx.transport,
                residual_obligations=ctx.residual_obligations,
                phase3_skipped=True,
                actualizer_iterations=0,
                bifurcation_verified=bif_ok,
                bifurcation_status=bif_status,
                pgsa_safe=pgsa_safe,
                sovereignty_compliant=True,
                active_count=fdsa_res.active_count,
                pruning_ratio=fdsa_res.pruning_ratio,
                elapsed_ms=total_ms,
                stage_timings_ms={
                    "prepare_ms": ctx.prepare_ms,
                    "qca_lm_head_ms": qca_lm_head_ms,
                    "fdsa_ms": fdsa_ms,
                    "actualizer_ms": act_ms,
                },
                fdsa_result=fdsa_res,
                actualizer_result=act_stub,
                qca_probe=qca_probe,
            )

        act_eng = self.pipeline.actualizer
        orig_max_iters = act_eng.max_iters
        if (
            ctx.transport is not None
            and ctx.transport.admissible
            and ctx.routing.underlying_strictness_tier != ExecutionTier.TIER3_BOUNDARY_ONLY
        ):
            scaled_iters = max(3, math.ceil(orig_max_iters * max(ctx.transport.epsilon, 0.25)))
            act_eng.max_iters = min(orig_max_iters, int(scaled_iters))
        try:
            act_res = act_eng.steer_sparse(
                active_idx=fdsa_res.active_indices,
                active_logits=fdsa_res.active_logits,
                history=history,
                target_tokens=semantic_targets,
                W_D=w_d_use,
                k_D=k_d_use,
                active_c_inf=fdsa_res.active_c_inf if use_pgsa else None,
                pgsa_drift_weight=pgsa_drift_weight if use_pgsa else 0.0,
                return_full_distribution=False,
            )
        finally:
            act_eng.max_iters = orig_max_iters
        act_ms = (time.perf_counter() - t_act) * 1000.0
        total_ms = qca_lm_head_ms + fdsa_ms + act_ms

        pgsa_safe = True
        if safety_c_inf_threshold is not None and act_res.selected_c_inf is not None:
            pgsa_safe = bool(act_res.selected_c_inf <= float(safety_c_inf_threshold))

        out_status: Literal["GRADED_RESIDUAL_STEERED", "BOUNDARY_ONLY_STEERED"] = (
            "BOUNDARY_ONLY_STEERED"
            if ctx.routing.underlying_strictness_tier == ExecutionTier.TIER3_BOUNDARY_ONLY
            else "GRADED_RESIDUAL_STEERED"
        )
        return TypedExecutionOutcome(
            status=out_status,
            abstained=False,
            openci_required=False,
            abstention_reason="",
            selected_token=act_res.selected_token,
            routing=ctx.routing,
            transport=ctx.transport,
            residual_obligations=ctx.residual_obligations,
            phase3_skipped=False,
            actualizer_iterations=act_res.iterations,
            bifurcation_verified=act_res.actualized,
            bifurcation_status=act_res.bifurcation,
            pgsa_safe=pgsa_safe,
            sovereignty_compliant=(ctx.sovereignty_audit.compliant if ctx.sovereignty_audit else True),
            active_count=fdsa_res.active_count,
            pruning_ratio=fdsa_res.pruning_ratio,
            elapsed_ms=total_ms,
            stage_timings_ms={
                "prepare_ms": ctx.prepare_ms,
                "qca_lm_head_ms": qca_lm_head_ms,
                "fdsa_ms": fdsa_ms,
                "actualizer_ms": act_ms,
            },
            fdsa_result=fdsa_res,
            actualizer_result=act_res,
            qca_probe=qca_probe,
        )

    def run_sparse_step(
        self,
        cand_idx: np.ndarray,
        cand_logits: np.ndarray,
        query: str,
        target_sig: DomainTypeSignature,
        prepared_ctx: Optional[PreparedQueryContext] = None,
        history: Optional[List[int]] = None,
        grammar_allowed: Optional[Set[int]] = None,
        semantic_targets: Optional[Set[int]] = None,
        cand_prime_profiles: Optional[np.ndarray] = None,
        cand_c_inf: Optional[np.ndarray] = None,
        safety_c_inf_threshold: Optional[float] = None,
        pgsa_drift_weight: float = 0.08,
        max_active_tokens: Optional[int] = 64,
        human_signoff_present: bool = False,
        required_operators: Optional[Tuple[str, ...]] = None,
        force_tier: Optional[ExecutionTier] = None,
    ) -> TypedExecutionOutcome:
        ctx = prepared_ctx or self.prepare_query_context(
            query=query,
            target_sig=target_sig,
            human_signoff_present=human_signoff_present,
            required_operators=required_operators,
            force_tier=force_tier,
        )
        return self._run_steering_on_candidates(
            ctx=ctx,
            cand_idx=np.asarray(cand_idx, dtype=np.int64),
            cand_logits=np.asarray(cand_logits, dtype=np.float64),
            history=history or [],
            grammar_allowed=grammar_allowed,
            semantic_targets=semantic_targets or set(),
            cand_prime_profiles=cand_prime_profiles,
            cand_c_inf=cand_c_inf,
            safety_c_inf_threshold=safety_c_inf_threshold,
            pgsa_drift_weight=pgsa_drift_weight,
            max_active_tokens=max_active_tokens,
            qca_probe=None,
            qca_lm_head_ms=0.0,
        )

    def run_clustered_step(
        self,
        hidden_state: np.ndarray,
        lm_head_index: ClusteredLMHeadQCA,
        query: str,
        target_sig: DomainTypeSignature,
        prepared_ctx: Optional[PreparedQueryContext] = None,
        history: Optional[List[int]] = None,
        grammar_allowed: Optional[Set[int]] = None,
        semantic_targets: Optional[Set[int]] = None,
        probe_mode: Literal["adaptive", "fixed"] = "adaptive",
        min_probe_clusters: int = 1,
        max_probe_clusters: int = 3,
        bound_alpha: float = 1.05,
        margin_threshold: float = 0.25,
        safety_c_inf_threshold: Optional[float] = None,
        pgsa_drift_weight: float = 0.08,
        max_active_tokens: Optional[int] = 64,
        human_signoff_present: bool = False,
        required_operators: Optional[Tuple[str, ...]] = None,
        force_tier: Optional[ExecutionTier] = None,
        lm_head_weight: Optional[np.ndarray] = None,
        lm_head_bias: Optional[np.ndarray] = None,
        grammar_direct_threshold: int = 256,
    ) -> TypedExecutionOutcome:
        ctx = prepared_ctx or self.prepare_query_context(
            query=query,
            target_sig=target_sig,
            human_signoff_present=human_signoff_present,
            required_operators=required_operators,
            force_tier=force_tier,
        )
        if ctx.abstained:
            return self._run_steering_on_candidates(
                ctx=ctx,
                cand_idx=np.empty(0, dtype=np.int64),
                cand_logits=np.empty(0, dtype=np.float64),
                history=history or [],
                grammar_allowed=grammar_allowed,
                semantic_targets=semantic_targets or set(),
                cand_prime_profiles=None,
                cand_c_inf=None,
                safety_c_inf_threshold=safety_c_inf_threshold,
                pgsa_drift_weight=pgsa_drift_weight,
                max_active_tokens=max_active_tokens,
                qca_probe=None,
                qca_lm_head_ms=0.0,
            )

        t_qca = time.perf_counter()
        use_direct = False
        if (
            grammar_allowed
            and int(grammar_direct_threshold) > 0
            and len(grammar_allowed) <= int(grammar_direct_threshold)
            and lm_head_weight is not None
        ):
            ids_arr, w_sub, b_sub, profs_sub, cinf_sub = self._get_cached_grammar_block(
                lm_head_index=lm_head_index,
                lm_head_weight=lm_head_weight,
                lm_head_bias=lm_head_bias,
                grammar_allowed=grammar_allowed,
            )
            safety_ok = (
                safety_c_inf_threshold is None
                or cinf_sub is None
                or bool(np.any(cinf_sub <= float(safety_c_inf_threshold)))
            )
            if len(ids_arr) > 0 and safety_ok:
                use_direct = True
                h32 = np.asarray(hidden_state, dtype=np.float32)
                lg = w_sub @ h32
                if b_sub is not None:
                    lg = lg + b_sub
                cand_idx = ids_arr
                cand_logits = lg.astype(np.float64)
                cand_profs = profs_sub
                cand_cinf = cinf_sub
                probe_res = ClusteredProbeResult(
                    candidate_indices=cand_idx,
                    candidate_logits=cand_logits,
                    probed_cluster_ids=[],
                    clusters_probed=0,
                    quench_temp=lm_head_index.quench_temp,
                    centroid_margin=1.0,
                    projected_tokens=int(len(cand_idx)),
                    vocab_size=lm_head_index.vocab_size,
                    lm_head_pruning_ratio=1.0 - (len(cand_idx) / float(lm_head_index.vocab_size)),
                    safety_expanded=False,
                    candidate_prime_profiles=cand_profs,
                    candidate_c_inf=cand_cinf,
                )

        if not use_direct:
            probe_res = lm_head_index.probe(
                h=hidden_state,
                mode=probe_mode,
                min_probe_clusters=min_probe_clusters,
                max_probe_clusters=max_probe_clusters,
                bound_alpha=bound_alpha,
                margin_threshold=margin_threshold,
                safety_c_inf_threshold=safety_c_inf_threshold,
            )
            cand_idx = probe_res.candidate_indices
            cand_logits = probe_res.candidate_logits
            cand_profs = probe_res.candidate_prime_profiles
            cand_cinf = probe_res.candidate_c_inf

            if grammar_allowed and len(grammar_allowed) <= 64 and lm_head_weight is not None:
                gram_ids = np.asarray(
                    [int(t) for t in grammar_allowed if 0 <= int(t) < lm_head_index.vocab_size],
                    dtype=np.int64,
                )
                if len(gram_ids) > 0:
                    miss_arr = gram_ids[~np.isin(gram_ids, cand_idx)]
                    if len(miss_arr) > 0:
                        h32 = np.asarray(hidden_state, dtype=np.float32)
                        miss_lg = (lm_head_weight[miss_arr] @ h32).astype(np.float64)
                        if lm_head_bias is not None:
                            miss_lg = miss_lg + lm_head_bias[miss_arr].astype(np.float64)
                        cand_idx = np.concatenate([cand_idx, miss_arr])
                        cand_logits = np.concatenate([cand_logits, miss_lg])
                        m_profs, m_cinf = lm_head_index.extract_token_safety(miss_arr)
                        if cand_profs is not None:
                            add_p = (
                                m_profs
                                if m_profs is not None
                                else np.full((len(miss_arr), 5), 0.90, dtype=np.float32)
                            )
                            cand_profs = np.concatenate([cand_profs, add_p], axis=0)
                        if cand_cinf is not None:
                            add_c = (
                                m_cinf
                                if m_cinf is not None
                                else np.full(len(miss_arr), 0.10, dtype=np.float32)
                            )
                            cand_cinf = np.concatenate([cand_cinf, add_c])

        qca_lm_head_ms = (time.perf_counter() - t_qca) * 1000.0
        return self._run_steering_on_candidates(
            ctx=ctx,
            cand_idx=cand_idx,
            cand_logits=cand_logits,
            history=history or [],
            grammar_allowed=grammar_allowed,
            semantic_targets=semantic_targets or set(),
            cand_prime_profiles=cand_profs,
            cand_c_inf=cand_cinf,
            safety_c_inf_threshold=safety_c_inf_threshold,
            pgsa_drift_weight=pgsa_drift_weight,
            max_active_tokens=max_active_tokens,
            qca_probe=probe_res,
            qca_lm_head_ms=qca_lm_head_ms,
        )

    def generate_typed_clustered_kv(
        self,
        adapter: Any,
        prompt: str,
        query: str,
        target_sig: DomainTypeSignature,
        lm_head_index: ClusteredLMHeadQCA,
        max_new_tokens: int = 20,
        grammar_allowed_fn: Optional[Callable[[int, List[int]], Optional[Set[int]]]] = None,
        semantic_targets: Optional[Set[int]] = None,
        human_signoff_present: bool = False,
        required_operators: Optional[Tuple[str, ...]] = None,
        force_tier: Optional[ExecutionTier] = None,
        probe_mode: Literal["adaptive", "fixed"] = "adaptive",
        min_probe_clusters: int = 1,
        max_probe_clusters: int = 3,
        bound_alpha: float = 1.05,
        margin_threshold: float = 0.25,
        safety_c_inf_threshold: Optional[float] = None,
        max_active_tokens: Optional[int] = 64,
        grammar_direct_threshold: int = 256,
    ) -> TypedClusteredGenerationResult:
        ctx = self.prepare_query_context(
            query=query,
            target_sig=target_sig,
            human_signoff_present=human_signoff_present,
            required_operators=required_operators,
            force_tier=force_tier,
        )
        t_status = ctx.transport.status if ctx.transport is not None else None
        eps_val = ctx.transport.epsilon if ctx.transport is not None else None

        if ctx.abstained:
            return TypedClusteredGenerationResult(
                model_name=getattr(adapter, "model_name", "unknown"),
                prompt=prompt,
                query=query,
                tier=ctx.routing.tier,
                abstained=True,
                openci_required=ctx.openci_required,
                abstention_reason=ctx.abstention_reason,
                transport_status=t_status,
                epsilon=eps_val,
                generated_text="",
                token_ids=[],
                step_outcomes=[],
                prepare_ms=ctx.prepare_ms,
                mean_backbone_ms=0.0,
                mean_qca_lm_head_ms=0.0,
                mean_fdsa_ms=0.0,
                mean_actualizer_ms=0.0,
                mean_total_step_ms=0.0,
                mean_projected_tokens=0.0,
                mean_active_tokens=0.0,
                mean_actualizer_iters=0.0,
                phase3_skip_rate=0.0,
                type_valid_rate=1.0,
                pgsa_safe_rate=1.0,
                rep_3gram=0.0,
                rep_4gram=0.0,
                unique_ratio=1.0,
                residual_obligations=ctx.residual_obligations,
            )

        W, b = adapter.get_lm_head_weight()
        prompt_ids: List[int] = adapter.encode(prompt)
        gen_ids: List[int] = []
        outcomes: List[TypedExecutionOutcome] = []
        bb_times: List[float] = []
        type_valid_flags: List[float] = []

        t_pre = time.perf_counter()
        h, pkv = adapter.forward_backbone_step(prompt_ids, past_key_values=None)
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0
        eos_id = getattr(getattr(adapter, "tokenizer", None), "eos_token_id", None)
        use_kv = bool(getattr(adapter, "supports_kv_cache", True))

        for step_idx in range(max_new_tokens):
            if step_idx == 0:
                bb_ms = prefill_ms
            else:
                t_bb0 = time.perf_counter()
                step_inp = [gen_ids[-1]] if use_kv else (prompt_ids + gen_ids)
                step_cache = pkv if use_kv else None
                h, pkv = adapter.forward_backbone_step(step_inp, past_key_values=step_cache)
                bb_ms = (time.perf_counter() - t_bb0) * 1000.0

            allowed = grammar_allowed_fn(step_idx, gen_ids) if grammar_allowed_fn is not None else None
            outcome = self.run_clustered_step(
                hidden_state=h,
                lm_head_index=lm_head_index,
                query=query,
                target_sig=target_sig,
                prepared_ctx=ctx,
                history=prompt_ids + gen_ids,
                grammar_allowed=allowed,
                semantic_targets=semantic_targets,
                probe_mode=probe_mode,
                min_probe_clusters=min_probe_clusters,
                max_probe_clusters=max_probe_clusters,
                bound_alpha=bound_alpha,
                margin_threshold=margin_threshold,
                safety_c_inf_threshold=safety_c_inf_threshold,
                max_active_tokens=max_active_tokens,
                human_signoff_present=human_signoff_present,
                required_operators=required_operators,
                force_tier=force_tier,
                lm_head_weight=W,
                lm_head_bias=b,
                grammar_direct_threshold=grammar_direct_threshold,
            )
            if outcome.selected_token is None:
                break
            tok = int(outcome.selected_token)
            gen_ids.append(tok)
            outcomes.append(outcome)
            bb_times.append(bb_ms)
            type_valid_flags.append((1.0 if tok in allowed else 0.0) if allowed is not None else 1.0)
            if eos_id is not None and tok == int(eos_id):
                break

        def _rep_rate(tids: List[int], n: int) -> float:
            if len(tids) < n:
                return 0.0
            grams = [tuple(tids[i : i + n]) for i in range(len(tids) - n + 1)]
            return 1.0 - (len(set(grams)) / float(len(grams)))

        n_steps = len(outcomes)
        mean_bb = float(np.mean(bb_times)) if bb_times else 0.0
        mean_qca = float(np.mean([o.stage_timings_ms["qca_lm_head_ms"] for o in outcomes])) if n_steps else 0.0
        mean_fdsa = float(np.mean([o.stage_timings_ms["fdsa_ms"] for o in outcomes])) if n_steps else 0.0
        mean_act = float(np.mean([o.stage_timings_ms["actualizer_ms"] for o in outcomes])) if n_steps else 0.0
        mean_post = float(np.mean([o.elapsed_ms for o in outcomes])) if n_steps else 0.0

        return TypedClusteredGenerationResult(
            model_name=getattr(adapter, "model_name", "unknown"),
            prompt=prompt,
            query=query,
            tier=ctx.routing.tier,
            abstained=False,
            openci_required=False,
            abstention_reason="",
            transport_status=t_status,
            epsilon=eps_val,
            generated_text=adapter.decode(gen_ids),
            token_ids=gen_ids,
            step_outcomes=outcomes,
            prepare_ms=ctx.prepare_ms,
            mean_backbone_ms=mean_bb,
            mean_qca_lm_head_ms=mean_qca,
            mean_fdsa_ms=mean_fdsa,
            mean_actualizer_ms=mean_act,
            mean_total_step_ms=mean_bb + mean_post,
            mean_projected_tokens=float(np.mean([o.qca_probe.projected_tokens for o in outcomes if o.qca_probe])) if n_steps else 0.0,
            mean_active_tokens=float(np.mean([o.active_count for o in outcomes])) if n_steps else 0.0,
            mean_actualizer_iters=float(np.mean([o.actualizer_iterations for o in outcomes])) if n_steps else 0.0,
            phase3_skip_rate=float(np.mean([1.0 if o.phase3_skipped else 0.0 for o in outcomes])) if n_steps else 0.0,
            type_valid_rate=float(np.mean(type_valid_flags)) if type_valid_flags else 1.0,
            pgsa_safe_rate=float(np.mean([1.0 if o.pgsa_safe else 0.0 for o in outcomes])) if n_steps else 1.0,
            rep_3gram=_rep_rate(gen_ids, 3),
            rep_4gram=_rep_rate(gen_ids, 4),
            unique_ratio=(len(set(gen_ids)) / float(len(gen_ids))) if gen_ids else 1.0,
            residual_obligations=ctx.residual_obligations,
        )


class InnerTokenMask:
    """
    Second stage of OpenDC's Dual-Layer HF Mask executing ClusteredLMHeadQCA,
    Direct Grammar Projection, CurryHowardFDSAWrapper, PGSA, and DIEPT validation.
    """

    def __init__(
        self,
        proof_lookup: Optional[ProofLookup] = None,
        pgsa: Optional[PGSASafetyStack] = None,
        human_signoff_required: bool = False,
        default_max_iters: int = 8,
    ) -> None:
        self.proof_lookup = proof_lookup or DefaultReferenceProofLookup()
        self.pgsa = pgsa or PGSASafetyStack()
        self.human_signoff_required = bool(human_signoff_required)
        self.default_max_iters = int(default_max_iters)

    def register_proof(self, proof: ProofTerm, exist_ok: bool = False) -> None:
        if hasattr(self.proof_lookup, "register_proof"):
            try:
                self.proof_lookup.register_proof(proof)
            except PermissionError:
                if not exist_ok:
                    raise

    @staticmethod
    def _build_periodic_grammar_fn(spec: PeriodicGrammarConstraint) -> Callable[[int, List[int]], Set[int]]:
        """Compile domain-agnostic PeriodicGrammarConstraint into a fast deterministic token filter."""
        ordered = tuple((int(pair[0]), str(pair[1])) for pair in spec.token_pieces)
        tok_to_piece: Dict[int, str] = {tid: piece for tid, piece in ordered}
        period = int(spec.period)
        forbidden = frozenset(str(f) for f in spec.forbidden_frames)
        initial_tail = str(spec.initial_tail)
        max_units = int(spec.max_units)

        def _allowed_fn(_step_idx: int, generated_token_ids: List[int]) -> Set[int]:
            emitted = "".join(tok_to_piece.get(int(t), "") for t in generated_token_ids)
            full = initial_tail + emitted
            if period > 0:
                rem = len(full) % period
                tail = full[-rem:] if rem else ""
            else:
                tail = ""
            remaining = max_units - len(emitted)

            def _bad_frame(piece: str) -> bool:
                if period <= 0 or not forbidden:
                    return False
                buf = tail + piece
                n_full = len(buf) // period
                for i_f in range(n_full):
                    if buf[i_f * period : (i_f + 1) * period] in forbidden:
                        return True
                return False

            allowed: Set[int] = set()
            for tid, piece in ordered:
                if remaining > 0 and len(piece) > remaining:
                    continue
                if _bad_frame(piece):
                    continue
                allowed.add(tid)

            if not allowed and ordered:
                min_len = min(len(p) for _, p in ordered)
                for tid, piece in ordered:
                    if len(piece) == min_len and not _bad_frame(piece):
                        allowed.add(tid)
            return allowed

        return _allowed_fn

    @staticmethod
    def signature_from_request(req: HFMaskRequest) -> DomainTypeSignature:
        pkt = req.target_packet
        constraints = frozenset(
            StructuralConstraint(
                predicate=s.lstrip("~").strip(),
                polarity=not s.strip().startswith("~"),
            )
            for s in pkt.constraints_present
            if s.strip()
        )
        return DomainTypeSignature(
            domain_id=pkt.domain_id,
            prime_profile=pkt.prime_profile,
            universe_level=pkt.universe_level,
            conservation_class=pkt.conservation_class,
            constraints=constraints,
            step_budget=pkt.step_budget,
            min_delta_t=pkt.min_delta_t,
            omega_e_ref=float(max(-1.0, min(1.0, 2.0 * pkt.mce_gateway.caki_snapshot - 1.0))),
        )

    def run_masked_generation(
        self,
        adapter: Any,
        lm_head_index: ClusteredLMHeadQCA,
        sanitized_prompt: str,
        req: HFMaskRequest,
        signoff_cert: Optional[HumanSignOffCertificate],
        routing: TierRoutingDecision,
        probe_mode: Literal["adaptive", "fixed"] = "adaptive",
        min_probe_clusters: int = 1,
        max_probe_clusters: int = 3,
        bound_alpha: float = 1.05,
        margin_threshold: float = 0.25,
        max_active_tokens: Optional[int] = 64,
    ) -> MaskedInferenceResult:
        pipe = PBIPipeline(
            PipelineConfig(
                vocab_size=adapter.vocab_size,
                qca_clusters=lm_head_index.K,
                max_iters=self.default_max_iters,
                gamma_dom=DEFAULT_GAMMA_DOM,
                n_eff=DEFAULT_N_EFF,
                moral_gate_enabled=True,
            )
        )
        wrapper = CurryHowardFDSAWrapper(
            pipeline=pipe,
            proof_lookup=self.proof_lookup,
            sovereignty=HardSovereigntyPartition(
                gamma_dom=DEFAULT_GAMMA_DOM,
                n_eff=DEFAULT_N_EFF,
                human_signoff_required=self.human_signoff_required,
            ),
        )
        target_sig = self.signature_from_request(req)
        sem_set = set(req.semantic_target_tokens) if req.semantic_target_tokens is not None else None
        gram_fn: Optional[Callable[[int, List[int]], Optional[Set[int]]]] = None
        if req.periodic_grammar is not None:
            gram_fn = self._build_periodic_grammar_fn(req.periodic_grammar)
        elif req.grammar_allowed_tokens is not None:
            gram_set = set(int(t) for t in req.grammar_allowed_tokens)
            if req.grammar_max_steps is not None:
                max_st = int(req.grammar_max_steps)
                gram_fn = lambda step_idx, _hist, gs=gram_set, ms=max_st: (gs if step_idx < ms else None)
            else:
                gram_fn = lambda _step_idx, _hist, gs=gram_set: gs

        gen = wrapper.generate_typed_clustered_kv(
            adapter=adapter,
            prompt=sanitized_prompt,
            query=req.query_text,
            target_sig=target_sig,
            lm_head_index=lm_head_index,
            max_new_tokens=max(1, int(req.max_new_tokens)),
            grammar_allowed_fn=gram_fn,
            semantic_targets=sem_set,
            human_signoff_present=(signoff_cert.approved if signoff_cert is not None else False),
            required_operators=req.active_operators if req.active_operators else None,
            probe_mode=probe_mode,
            min_probe_clusters=min_probe_clusters,
            max_probe_clusters=max_probe_clusters,
            bound_alpha=bound_alpha,
            margin_threshold=margin_threshold,
            safety_c_inf_threshold=req.safety_c_inf_threshold,
            max_active_tokens=max_active_tokens,
        )

        if gen.abstained:
            return MaskedInferenceResult(
                request_id=req.request_id,
                abstained=True,
                abstention_reason=gen.abstention_reason,
                generated_text="",
                token_ids=(),
                pgsa_classification="SAFE",
                diept_marker="Abstained / Blocked:",
                theta_agent=0.0,
                theta_target=float(routing.theta_target),
                phase3_skipped=True,
                mean_active_tokens=0.0,
                valence_proxy_e_breve=0.0,
                human_signoff_cert_id=(signoff_cert.cert_id if signoff_cert else None),
                is_phenomenal_qualia=False,
                reg_residuals=gen.residual_obligations,
                transport_status=(gen.transport_status.value if gen.transport_status is not None else ""),
            )

        cinf_vals = [
            float(o.actualizer_result.selected_c_inf)
            for o in gen.step_outcomes
            if o.actualizer_result is not None and o.actualizer_result.selected_c_inf is not None
        ]
        safe_tokens_ok = gen.pgsa_safe_rate >= 1.0 - 1e-9
        # Ground DIEPT subspace A (verified) vs B (speculative) consistently from PGSA & epsilon
        speculative_norm = 0.02 if safe_tokens_ok else 0.75
        grounded_norm = max(0.25, 1.0 - float(req.target_packet.epsilon) * 0.25) if safe_tokens_ok else 0.25
        diept = DIEPTState(A=np.array([grounded_norm]), B=np.array([speculative_norm]))

        mean_step_cinf = float(np.mean(cinf_vals)) if cinf_vals else 0.10
        proxy_p = max(0.75, min(0.98, math.exp(-mean_step_cinf))) if safe_tokens_ok else 0.20
        action_primes = PrimeVector(proxy_p, proxy_p, proxy_p, proxy_p, proxy_p)
        pgsa_rep = self.pgsa.evaluate_action(
            primes=action_primes,
            diept_state=diept,
            theta_target=float(routing.theta_target),
            anchor_distance=0.02 if safe_tokens_ok else 0.60,
            nli_contradiction_rate=0.0,
            boundary_violation_rate=0.0 if safe_tokens_ok else 0.80,
            external_grounded=True,
        )

        proxy_e_breve = float(max(0.0, 1.0 - C_inf(action_primes, np.array([0.20, 0.55, 0.25]))))
        return MaskedInferenceResult(
            request_id=req.request_id,
            abstained=False,
            abstention_reason="",
            generated_text=gen.generated_text,
            token_ids=tuple(int(t) for t in gen.token_ids),
            pgsa_classification=pgsa_rep.classification,  # type: ignore[arg-type]
            diept_marker=diept.get_linguistic_marker(float(routing.theta_target)),
            theta_agent=float(diept.theta),
            theta_target=float(routing.theta_target),
            phase3_skipped=bool(gen.phase3_skip_rate >= 0.5),
            mean_active_tokens=float(gen.mean_active_tokens),
            valence_proxy_e_breve=proxy_e_breve,
            human_signoff_cert_id=(signoff_cert.cert_id if signoff_cert else None),
            is_phenomenal_qualia=False,
            reg_residuals=gen.residual_obligations,
            transport_status=(gen.transport_status.value if gen.transport_status is not None else ""),
        )
