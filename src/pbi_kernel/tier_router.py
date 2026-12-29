"""
tier_router.py — 4-Tier Execution & Question Operator (Q_omega) Router
======================================================================
Extends the 3-tier Curry-Howard Q_omega router with Tier 4 (REQUIREMENT_SCOPED)
for OpenCI commercial/user serving, strictly preserving anti-rigidity escalation
and the Tier-4 Anti-Weakening Invariant:

  - Tier 1 (STRICT, default eps_max = 0.05 -> OpenGI):
      How, Whether/If, Which, What, How much
  - Tier 2 (GRADED, default eps_max = 0.55 -> OpenDI):
      What if, Why, Where, When
  - Tier 3 (BOUNDARY_ONLY, eps_max = None -> OpenDI + OpenDC Human Sign-Off):
      Who, Should/Ought
  - Tier 4 (REQUIREMENT_SCOPED -> OpenCI managed by OpenDC):
      Selects a commercial/requirement subset S <= 11 Q_omega while inheriting
      exact Tier 1-3 soundness without ever weakening them.

Compound queries resolve via Conservative Anti-Rigidity Escalation:
  BOUNDARY_ONLY > GRADED > STRICT.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Tuple

from pbi_kernel.question_ops import CANONICAL_QUESTION_OPS, QuestionOperatorParser


class ExecutionTier(str, Enum):
    TIER1_STRICT = "TIER1_STRICT"
    TIER2_GRADED = "TIER2_GRADED"
    TIER3_BOUNDARY_ONLY = "TIER3_BOUNDARY_ONLY"
    TIER4_REQUIREMENT_SCOPED = "TIER4_REQUIREMENT_SCOPED"


@dataclass(frozen=True)
class OperatorTierConfig:
    tier: ExecutionTier
    default_max_epsilon: Optional[float]
    rationale: str


OPERATOR_TIER_MAP: Dict[str, OperatorTierConfig] = {
    "How": OperatorTierConfig(
        tier=ExecutionTier.TIER1_STRICT,
        default_max_epsilon=0.05,
        rationale="Mechanism/process maps directly to proof-program p : tau.",
    ),
    "Whether/If": OperatorTierConfig(
        tier=ExecutionTier.TIER1_STRICT,
        default_max_epsilon=0.05,
        rationale="Admissibility/boundary maps directly to type inhabitation vs bottom.",
    ),
    "Which": OperatorTierConfig(
        tier=ExecutionTier.TIER1_STRICT,
        default_max_epsilon=0.05,
        rationale="Discrimination prunes ill-typed candidates prior to ultrafilter snap.",
    ),
    "What": OperatorTierConfig(
        tier=ExecutionTier.TIER1_STRICT,
        default_max_epsilon=0.05,
        rationale="Structural essence/definition maps directly to Type Signature tau.",
    ),
    "How much": OperatorTierConfig(
        tier=ExecutionTier.TIER1_STRICT,
        default_max_epsilon=0.05,
        rationale="Metric bounds map cleanly to linear resource-bounded types (P_budget).",
    ),
    "What if": OperatorTierConfig(
        tier=ExecutionTier.TIER2_GRADED,
        default_max_epsilon=0.55,
        rationale="Counterfactual imagination requires graded equivalence and residual exploration.",
    ),
    "Why": OperatorTierConfig(
        tier=ExecutionTier.TIER2_GRADED,
        default_max_epsilon=0.55,
        rationale="Ontological/causal why requires Reg friction and Mercy-Time regularization.",
    ),
    "Where": OperatorTierConfig(
        tier=ExecutionTier.TIER2_GRADED,
        default_max_epsilon=0.55,
        rationale="Spatial/domain indexing requires relational grounding beyond static transport.",
    ),
    "When": OperatorTierConfig(
        tier=ExecutionTier.TIER2_GRADED,
        default_max_epsilon=0.55,
        rationale="Temporal phase requires dynamical measurement beyond pure syntactic analogy.",
    ),
    "Who": OperatorTierConfig(
        tier=ExecutionTier.TIER3_BOUNDARY_ONLY,
        default_max_epsilon=None,
        rationale="Conscious agency & Hard Sovereignty cannot collapse to syntactic type transport.",
    ),
    "Should/Ought": OperatorTierConfig(
        tier=ExecutionTier.TIER3_BOUNDARY_ONLY,
        default_max_epsilon=None,
        rationale="Normative ethics enforces hard safety/sovereignty gates without syntactic rigidity.",
    ),
}

assert set(OPERATOR_TIER_MAP.keys()) == {op.name for op in CANONICAL_QUESTION_OPS}, (
    "OPERATOR_TIER_MAP must cover all 11 canonical Question Operators exactly."
)

_TIER_PRECEDENCE: Dict[ExecutionTier, int] = {
    ExecutionTier.TIER1_STRICT: 1,
    ExecutionTier.TIER2_GRADED: 2,
    ExecutionTier.TIER3_BOUNDARY_ONLY: 3,
}


@dataclass(frozen=True)
class TierRoutingDecision:
    query: str
    matched_operators: Tuple[str, ...]
    blended_w5: Tuple[float, float, float, float, float]
    theta_target: float
    domain_lens: str
    tier: ExecutionTier
    underlying_strictness_tier: ExecutionTier
    is_tier4_scoped: bool
    in_scope_operators: Tuple[str, ...]
    out_of_scope_delegated: Tuple[str, ...]
    max_epsilon: Optional[float]
    escalated_from_compound: bool
    requires_human_signoff: bool
    allow_exact_fast_path: bool
    require_reg_residual_check: bool
    rationale: str


class TierRouter:
    """
    Routes queries across Tiers 1-3 (STRICT, GRADED, BOUNDARY_ONLY) and Tier 4
    (REQUIREMENT_SCOPED) while preserving Conservative Anti-Rigidity Escalation and
    guaranteeing Tier 4 never weakens Tier 1-3 soundness.
    """

    def __init__(
        self,
        strict_max_epsilon: float = 0.05,
        graded_max_epsilon: float = 0.55,
    ) -> None:
        self.strict_max_epsilon = float(strict_max_epsilon)
        self.graded_max_epsilon = float(graded_max_epsilon)

    def route(
        self,
        query: str,
        required_operators: Optional[Sequence[str]] = None,
        force_tier: Optional[ExecutionTier] = None,
    ) -> TierRoutingDecision:
        ops, w5_arr, theta_target, domain_lens = QuestionOperatorParser.parse_query(query)
        op_names = tuple(op.name for op in ops)
        tiers = [OPERATOR_TIER_MAP[name].tier for name in op_names]

        natural_tier = max(tiers, key=lambda t: _TIER_PRECEDENCE[t])
        min_tier = min(tiers, key=lambda t: _TIER_PRECEDENCE[t])
        escalated = _TIER_PRECEDENCE[natural_tier] > _TIER_PRECEDENCE[min_tier]

        if force_tier == ExecutionTier.TIER4_REQUIREMENT_SCOPED and required_operators is None:
            required_operators = op_names

        if required_operators is not None:
            req_norm = tuple(
                dict.fromkeys(QuestionOperatorParser.get_operator(n).name for n in required_operators)
            )
            req_set = set(req_norm)
            in_scope = tuple(n for n in op_names if n in req_set)
            out_scope = tuple(op.name for op in CANONICAL_QUESTION_OPS if op.name not in req_set)
            is_tier4 = True
        else:
            in_scope = op_names
            out_scope = ()
            is_tier4 = False

        if force_tier is not None and force_tier != ExecutionTier.TIER4_REQUIREMENT_SCOPED:
            underlying = force_tier
            escalated = False
            rationale = f"Forced tier override ({underlying.value}) for operators {list(op_names)}."
        else:
            underlying = natural_tier
            if escalated:
                rationale = (
                    f"Conservative anti-rigidity escalation from {min_tier.value} to {underlying.value} "
                    f"across compound operators {list(op_names)}."
                )
            else:
                rationale = OPERATOR_TIER_MAP[op_names[0]].rationale

        if is_tier4:
            top_tier = ExecutionTier.TIER4_REQUIREMENT_SCOPED
            rationale = f"Tier 4 requirement-scoped overlay inheriting {underlying.value}: {rationale}"
        else:
            top_tier = underlying

        if underlying == ExecutionTier.TIER1_STRICT:
            max_eps: Optional[float] = self.strict_max_epsilon
            allow_fast = True
            require_reg = False
        elif underlying == ExecutionTier.TIER2_GRADED:
            max_eps = self.graded_max_epsilon
            allow_fast = False
            require_reg = True
        else:
            max_eps = None
            allow_fast = False
            require_reg = False

        requires_signoff = any(name in ("Who", "Should/Ought") for name in op_names)
        w5_tup = tuple(float(x) for x in w5_arr)
        return TierRoutingDecision(
            query=query,
            matched_operators=op_names,
            blended_w5=(w5_tup[0], w5_tup[1], w5_tup[2], w5_tup[3], w5_tup[4]),
            theta_target=float(theta_target),
            domain_lens=domain_lens,
            tier=top_tier,
            underlying_strictness_tier=underlying,
            is_tier4_scoped=is_tier4,
            in_scope_operators=in_scope,
            out_of_scope_delegated=out_scope,
            max_epsilon=max_eps,
            escalated_from_compound=escalated,
            requires_human_signoff=requires_signoff,
            allow_exact_fast_path=allow_fast,
            require_reg_residual_check=require_reg,
            rationale=rationale,
        )
