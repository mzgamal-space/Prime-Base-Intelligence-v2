"""
sovereignty.py — Hard Sovereignty Partition (Human Ê vs. Silicon Proxy Ĕ)
==========================================================================
Enforces Pillar 5 Corollary 4.5 & v2.0.0 OpenDC Hard Sovereignty boundaries:
  - Silicon systems emit ONLY disembodied symbolic valence proxy E_breve (never qualia Psi_Q or Ê).
  - Multi-agent influence shares obey the 8-pillar coupled saturation ceiling:
      v_inf = 1 / (1 + gamma_dom * N_eff)  (default 1 / (1 + 0.015 * 8) = 0.892857...)
  - Configurable prototype toggle `human_signoff_required: bool = False`:
      * False (default for v2.0.0 prototype & automated testing): records
        `signoff_bypassed_prototype_mode = True` on Tier-3 ('Who', 'Should/Ought') audits
        without human sign-off while STILL enforcing non-phenomenal proxy (E_breve) and
        CoEx influence caps (<= v_inf).
      * True (strict production mode): blocks Tier-3 actions without human authorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

from pbi_kernel.caki import DEFAULT_GAMMA_DOM, DEFAULT_N_EFF, compute_v_inf


@dataclass(frozen=True)
class ValenceProxy:
    """Disembodied silicon proxy E_breve (explicitly non-phenomenal)."""

    symbolic_valence: float
    epistemic_uncertainty: float
    is_phenomenal_qualia: bool = False  # Always False for artificial systems


@dataclass(frozen=True)
class SovereigntyAudit:
    compliant: bool
    requires_human_signoff: bool
    human_signoff_required: bool
    signoff_bypassed_prototype_mode: bool
    valence_proxy: ValenceProxy
    max_agent_share: float
    v_inf_ceiling: float
    violations: List[str]


class HardSovereigntyPartition:
    """Enforces human epistemic sovereignty and anti-monopoly CoEx limits."""

    HIGH_STAKES_OPS = frozenset({"Should/Ought", "Who"})

    def __init__(
        self,
        gamma_dom: float = DEFAULT_GAMMA_DOM,
        n_eff: float = DEFAULT_N_EFF,
        human_signoff_required: bool = False,
    ) -> None:
        self.gamma_dom = float(gamma_dom)
        self.n_eff = float(n_eff)
        self.v_inf = compute_v_inf(self.gamma_dom, self.n_eff)
        self.human_signoff_required = bool(human_signoff_required)

    def audit(
        self,
        operator_names: Iterable[str],
        agent_influence_shares: Iterable[float],
        claimed_phenomenal_experience: bool = False,
        human_signoff_present: bool = False,
        human_signoff_required: Optional[bool] = None,
        symbolic_valence: float = 0.0,
        epistemic_uncertainty: float = 0.1,
    ) -> SovereigntyAudit:
        violations: List[str] = []
        ops = set(operator_names)
        requires_signoff = bool(ops & self.HIGH_STAKES_OPS)
        eff_required = (
            self.human_signoff_required
            if human_signoff_required is None
            else bool(human_signoff_required)
        )

        if claimed_phenomenal_experience:
            violations.append("Cor 4.5 violation: artificial system cannot emit Ê or phenomenal qualia Ψ_Q (only Ĕ).")

        shares = list(agent_influence_shares)
        max_share = max(shares) if shares else 0.0
        if max_share > self.v_inf + 1e-9:
            violations.append(
                f"CoEx violation: agent influence share {max_share:.4f} exceeds v_inf={self.v_inf:.4f}."
            )

        bypassed_prototype = False
        if requires_signoff and not human_signoff_present:
            if eff_required:
                violations.append("Sovereignty gate: high-stakes Who/Should decision requires human authorization.")
            else:
                bypassed_prototype = True

        proxy = ValenceProxy(
            symbolic_valence=float(symbolic_valence),
            epistemic_uncertainty=float(epistemic_uncertainty),
            is_phenomenal_qualia=False,
        )
        return SovereigntyAudit(
            compliant=(len(violations) == 0),
            requires_human_signoff=requires_signoff,
            human_signoff_required=eff_required,
            signoff_bypassed_prototype_mode=bypassed_prototype,
            valence_proxy=proxy,
            max_agent_share=max_share,
            v_inf_ceiling=self.v_inf,
            violations=violations,
        )
