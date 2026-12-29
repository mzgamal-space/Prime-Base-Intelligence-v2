"""
profiles.py — Tier 4 Commercial RequirementProfiles & Anti-Weakening Evaluator (OpenCI)
========================================================================================
Implements declarative commercial/user RequirementProfiles scoped to any subset S <= 11
canonical Q_omega operators while strictly enforcing the Tier-4 Anti-Weakening Invariant:
  - Underlying strictness tier (Tier 1 STRICT, Tier 2 GRADED, Tier 3 BOUNDARY_ONLY) is
    never weakened or overwritten by Tier 4 scoping
  - Tier 2 and Tier 3 queries never incur Tier-1 syntactic rigidity (0.0% rigidity)
  - Out-of-scope operators carry explicit ContractualDelegationCerts referencing P1-P8
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.consilience_standard import CANONICAL_OP_NAMES, P1_P8_COOPERATION_MATRIX, PILLAR_IDS
from pbi_kernel.question_ops import QuestionOperatorParser
from pbi_kernel.tier_router import ExecutionTier, TierRouter, TierRoutingDecision


def _primary_pillar_for(op_name: str) -> str:
    row = P1_P8_COOPERATION_MATRIX.get(op_name, {})
    for pid in PILLAR_IDS:
        if row.get(pid) == "PRIMARY":
            return pid
    return "P1"


@dataclass(frozen=True)
class RequirementProfile:
    """Declarative Tier-4 commercial/user serving policy for OpenCI."""

    profile_id: str
    tenant_id: str
    required_operators: Tuple[str, ...]
    domain_pack: str = "general"
    max_latency_ms: float = 50.0
    allow_graded_fallback: bool = True
    coex_share_cap: float = DEFAULT_V_INF_8
    requires_human_signoff_passthrough: bool = True

    def __post_init__(self) -> None:
        if not str(self.profile_id).strip():
            raise ValueError("profile_id must be non-empty.")
        if not self.required_operators:
            raise ValueError("required_operators must contain at least one canonical Q_omega operator.")
        norm_ops = tuple(
            dict.fromkeys(QuestionOperatorParser.get_operator(op).name for op in self.required_operators)
        )
        if not (1 <= len(norm_ops) <= len(CANONICAL_OP_NAMES)):
            raise ValueError("required_operators must be a valid non-empty subset of the 11 Q_omega operators.")
        object.__setattr__(self, "required_operators", norm_ops)
        if not (0.0 < float(self.coex_share_cap) <= DEFAULT_V_INF_8 + 1e-6):
            raise ValueError(
                f"coex_share_cap must lie in (0, v_inf={DEFAULT_V_INF_8:.6f}]; got {self.coex_share_cap}"
            )
        if float(self.max_latency_ms) <= 0.0:
            raise ValueError("max_latency_ms must be > 0.")


@dataclass(frozen=True)
class ContractualDelegationCert:
    """Explicit delegation certificate for each out-of-scope operator (Q_omega \\ S)."""

    delegated_operator: str
    owning_pillar: str
    delegation_reason: str
    inherited_from_tier: str
    requirement_profile_id: str


@dataclass(frozen=True)
class ScopedRouteAudit:
    profile: RequirementProfile
    routing: TierRoutingDecision
    natural_routing: TierRoutingDecision
    in_scope_operators: Tuple[str, ...]
    out_of_scope_delegations: Tuple[ContractualDelegationCert, ...]
    preserves_underlying_tier: bool


class RequirementScopeEvaluator:
    """
    Validates Tier-4 RequirementProfile scoping against Tier 1-3 soundness without weakening.
    """

    def __init__(self, router: TierRouter | None = None) -> None:
        self.router = router or TierRouter()

    def evaluate(self, query_text: str, profile: RequirementProfile) -> ScopedRouteAudit:
        nat = self.router.route(query_text)
        scoped = self.router.route(query_text, required_operators=profile.required_operators)

        preserves = bool(
            scoped.tier == ExecutionTier.TIER4_REQUIREMENT_SCOPED
            and scoped.underlying_strictness_tier == nat.underlying_strictness_tier
            and scoped.requires_human_signoff == nat.requires_human_signoff
            and scoped.max_epsilon == nat.max_epsilon
            and scoped.allow_exact_fast_path == nat.allow_exact_fast_path
            and scoped.require_reg_residual_check == nat.require_reg_residual_check
        )

        # Tier-2/3 non-rigidity invariant check
        if nat.underlying_strictness_tier in (ExecutionTier.TIER2_GRADED, ExecutionTier.TIER3_BOUNDARY_ONLY):
            if scoped.allow_exact_fast_path or (
                nat.underlying_strictness_tier == ExecutionTier.TIER3_BOUNDARY_ONLY
                and not scoped.requires_human_signoff
            ):
                preserves = False

        tier_lookup: Dict[str, ExecutionTier] = {}
        for op_name in scoped.out_of_scope_delegated:
            tier_lookup[op_name] = self.router.route(op_name).underlying_strictness_tier

        delegations = tuple(
            ContractualDelegationCert(
                delegated_operator=op_name,
                owning_pillar=_primary_pillar_for(op_name),
                delegation_reason=f"Out of scope for RequirementProfile '{profile.profile_id}'; permanent L4->L3 still requires 11/11.",
                inherited_from_tier=tier_lookup[op_name].value,
                requirement_profile_id=profile.profile_id,
            )
            for op_name in scoped.out_of_scope_delegated
        )

        return ScopedRouteAudit(
            profile=profile,
            routing=scoped,
            natural_routing=nat,
            in_scope_operators=scoped.in_scope_operators,
            out_of_scope_delegations=delegations,
            preserves_underlying_tier=preserves,
        )
