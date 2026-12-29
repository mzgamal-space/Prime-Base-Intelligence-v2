"""
marketplace.py — Pillar-8 WisdomMarketplace (Pattern-as-a-Service, CoEx Cap & Friction Attribution)
==================================================================================================
Commercial Pattern-as-a-Service layer inside OpenCI aligned with Pillar 8 (v1.0) & Consilience v1.4:
  - Ranks certified L2-L3 patterns by Landauer P_wisdom [bits/s] = (C_problem * CAKI) / t and CAKI
  - Enforces Pillar-8 Anti-Monopoly CoEx ceiling: max_tenant_share <= v_inf = 1/(1 + 0.015*8) = 0.8929
  - Credits ONLY verified exogenous contributors (`EXOGENOUS_REALITY_OUTCOME` / `TOOL_MEASUREMENT`)
    when their friction traces tighten contraction or resolve L4 stalemates (0 credit for AI_GENERATED)
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

from pbi_kernel.caki import DEFAULT_V_INF_8, wisdom_power_bits_per_s
from pbi_kernel.mce import KnowledgeLayer
from prime_bus.schemas import L4FrictionEvent, ProvenanceTag


@dataclass(frozen=True)
class MarketplaceListing:
    pattern_id: str
    tenant_id: str
    domain: str
    layer: KnowledgeLayer
    caki: float
    p_wisdom_bits_per_s: float
    def_omega: float
    p_hat_D: float
    certified: bool
    coex_blocked: bool = False
    attribution_credits: float = 0.0
    summary: str = ""


@dataclass(frozen=True)
class FrictionAttributionRecord:
    event_id: str
    contributor_id: str
    attributed_pattern_id: str
    provenance: ProvenanceTag
    k_d_improvement: float
    credit_awarded: float
    reason: str


class WisdomMarketplace:
    """
    Pillar-8 Pattern-as-a-Service Marketplace inside OpenCI.
    """

    def __init__(
        self,
        max_def_allowed: float = 0.15,
        min_caki_allowed: float = 0.55,
        coex_share_cap: float = DEFAULT_V_INF_8,
    ) -> None:
        self.max_def_allowed = float(max_def_allowed)
        self.min_caki_allowed = float(min_caki_allowed)
        self.coex_share_cap = float(coex_share_cap)
        self._listings: Dict[str, MarketplaceListing] = {}
        self._attributions: List[FrictionAttributionRecord] = []
        self._lock = threading.RLock()

    def _would_violate_coex(self, tenant_id: str) -> bool:
        cert_listings = [it for it in self._listings.values() if it.certified]
        total = len(cert_listings)
        if total == 0:
            return False
        other_tenants = {it.tenant_id for it in cert_listings if it.tenant_id != tenant_id}
        own_cnt = sum(1 for it in cert_listings if it.tenant_id == tenant_id)
        if not other_tenants and total < 8:
            # Allow multi-tenant bootstrapping until multi-tenant share exceeds 8 patterns
            return False
        projected_share = float(own_cnt + 1) / float(total + 1)
        return projected_share > (self.coex_share_cap + 1e-9)

    def publish_pattern(
        self,
        pattern_id: str,
        tenant_id: str,
        domain: str,
        layer: KnowledgeLayer,
        caki: float,
        def_omega: float,
        p_hat_D: float,
        c_problem_bits: float = 256.0,
        elapsed_s: float = 0.05,
        summary: str = "",
        allow_coex_rejection: bool = True,
    ) -> MarketplaceListing:
        pw = wisdom_power_bits_per_s(c_problem_bits, caki, elapsed_s)
        quality_ok = bool(
            layer <= KnowledgeLayer.L3_CROSS_DOMAIN
            and def_omega <= self.max_def_allowed
            and caki >= self.min_caki_allowed
        )
        with self._lock:
            coex_blocked = bool(quality_ok and self._would_violate_coex(tenant_id))
            if coex_blocked and not allow_coex_rejection:
                raise PermissionError(
                    f"Pillar-8 CoEx violation: admitting pattern '{pattern_id}' for tenant '{tenant_id}' "
                    f"would exceed coex_share_cap={self.coex_share_cap:.4f}."
                )
            certified = bool(quality_ok and not coex_blocked)
            listing = MarketplaceListing(
                pattern_id=pattern_id,
                tenant_id=tenant_id,
                domain=domain,
                layer=layer,
                caki=float(caki),
                p_wisdom_bits_per_s=float(pw),
                def_omega=float(def_omega),
                p_hat_D=float(p_hat_D),
                certified=certified,
                coex_blocked=coex_blocked,
                attribution_credits=0.0,
                summary=summary,
            )
            self._listings[pattern_id] = listing
            return listing

    def tenant_shares(self) -> Dict[str, float]:
        with self._lock:
            cert_listings = [it for it in self._listings.values() if it.certified]
            total = len(cert_listings)
            if total == 0:
                return {}
            counts: Dict[str, int] = {}
            for it in cert_listings:
                counts[it.tenant_id] = counts.get(it.tenant_id, 0) + 1
            return {tid: cnt / float(total) for tid, cnt in counts.items()}

    def max_tenant_share(self) -> float:
        shares = self.tenant_shares()
        return max(shares.values()) if shares else 0.0

    def record_friction_attribution(
        self,
        event: L4FrictionEvent,
        contributor_id: str,
        k_d_improvement: float = 0.05,
    ) -> Optional[FrictionAttributionRecord]:
        if event.attributed_pattern_id is None:
            return None
        if event.synthetic_lineage_id is not None or float(event.chi_contra_signal) > 0.0:
            return None
        if event.provenance not in (ProvenanceTag.EXOGENOUS_REALITY_OUTCOME, ProvenanceTag.TOOL_MEASUREMENT):
            return None

        mult = 10.0 if event.provenance == ProvenanceTag.EXOGENOUS_REALITY_OUTCOME else 8.0
        credit = round(max(0.0, float(k_d_improvement)) * mult, 4)

        with self._lock:
            rec = FrictionAttributionRecord(
                event_id=event.event_id,
                contributor_id=contributor_id,
                attributed_pattern_id=event.attributed_pattern_id,
                provenance=event.provenance,
                k_d_improvement=float(k_d_improvement),
                credit_awarded=credit,
                reason=f"Exogenous {event.provenance.value} refined pattern '{event.attributed_pattern_id}'.",
            )
            self._attributions.append(rec)
            if event.attributed_pattern_id in self._listings:
                old = self._listings[event.attributed_pattern_id]
                self._listings[event.attributed_pattern_id] = replace(
                    old, attribution_credits=round(old.attribution_credits + credit, 4)
                )
            return rec

    def query_patterns(
        self,
        domain: Optional[str] = None,
        certified_only: bool = True,
    ) -> List[MarketplaceListing]:
        with self._lock:
            items = list(self._listings.values())
        if domain is not None:
            items = [it for it in items if it.domain == domain]
        if certified_only:
            items = [it for it in items if it.certified]
        items.sort(key=lambda it: (it.p_wisdom_bits_per_s, it.caki, -it.def_omega), reverse=True)
        return items

    def attribution_history(self) -> List[FrictionAttributionRecord]:
        with self._lock:
            return list(self._attributions)
