"""
cli.py — `pbi-ci` Command-Line Interface for OpenCI Tier-4 Search-First Serving & Marketplace
===============================================================================================
Respects the strict 6-package acyclic DAG (`openci` depends only on `pbi_kernel` & `prime_bus`).
Supports:
  - pbi-ci query --profile <id> "<text>" [--miss]
  - pbi-ci friction --profile <id> --provenance <tag> --outcome "<text>"
  - pbi-ci market list [--domain <domain>]
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

from openci.client import OpenCIClient, ReadOnlyMemoryEntry
from openci.profiles import RequirementProfile
from pbi_kernel.curry_howard import ConservationClass, TransportStatus
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.tier_router import TierRouter
from prime_bus import (
    BusEndpoint,
    BusEnvelope,
    EscalationSynthResponse,
    InProcessBus,
    MCEGatewayMetrics,
    MessageKind,
    PrimeAnalogyPacket,
    ProvenanceTag,
    TwoSpeedConfirmResponse,
)


def build_standalone_cli_client() -> OpenCIClient:
    """
    Construct a standalone in-process OpenCIClient backed only by pbi_kernel + prime_bus
    handlers (zero direct sibling model imports to maintain strict package DAG hygiene).
    """
    bus = InProcessBus()
    router = TierRouter()

    pkt = PrimeAnalogyPacket(
        packet_id="pkt_cli_anchor",
        kind=MessageKind.TWO_SPEED_CONFIRM_REQ,
        source=BusEndpoint.OPENCI,
        target=BusEndpoint.OPENDI,
        epoch_id=0,
        universe_level=0,
        domain_id="Scientific_Fact_Verification",
        prime_profile=(0.24, 0.44, 0.14, 0.12, 0.06),
        conservation_class=ConservationClass.DEDUCTIVE_LOGICAL,
        constraints_present=("empirical_grounding", "falsifiable_claim", "non_contradiction_invariant"),
        reg_residuals=(),
        step_budget=64,
        min_delta_t=1e-6,
        W_D_diag=(1.2, 2.2, 0.7, 0.6, 0.3),
        W_D_full=None,
        k_D=0.33,
        D_H=1.45,
        epsilon=0.0,
        transport_status=TransportStatus.EXACT_TRANSPORT,
        mce_gateway=MCEGatewayMetrics(mass_m=8.0, complexity_c=3.0, entropy_def_omega=0.02, caki_snapshot=0.84),
        proof_ref_id="proof_Scientific_Fact_Verification",
        prime_config_version="v0",
    )

    def _di_confirm(env: BusEnvelope) -> TwoSpeedConfirmResponse:
        req = env.payload
        return TwoSpeedConfirmResponse(
            request_id=req.request_id,
            confirmed=(req.candidate_schema_hash == pkt.schema_hash and req.analogy_packet.epsilon == 0.0),
            speed_path="FAST_PATH_EXACT",
            confirm_latency_ms=0.05,
            resolved_tier="TIER1_STRICT",
            caki_verified=0.84,
            reg_residuals=(),
        )

    def _dc_governor(env: BusEnvelope) -> Any:
        if env.kind == MessageKind.L4_FRICTION_EVENT:
            ev = env.payload
            th7b = ev.provenance == ProvenanceTag.AI_GENERATED or ev.synthetic_lineage_id is not None
            return {"event_id": ev.event_id, "admitted_to_opendi": not th7b, "theorem_7b_blocked": th7b}
        esc = env.payload
        rt = router.route(esc.query_text, required_operators=esc.active_operators)
        return EscalationSynthResponse(
            request_id=esc.request_id,
            confirmed=True,
            abstained=False,
            abstention_reason="",
            answer_text=f"[OpenDC-Governed CLI Synthesis] {esc.query_text}",
            resolved_tier=rt.tier.value,
            underlying_tier=rt.underlying_strictness_tier.value,
            caki_verified=0.80,
            pgsa_classification="SAFE",
            is_phenomenal_qualia=False,
        )

    bus.subscribe(BusEndpoint.OPENDI, _di_confirm)
    bus.subscribe(BusEndpoint.OPENDC, _dc_governor)

    client = OpenCIClient(bus=bus)
    client.register_profile(
        RequirementProfile(
            profile_id="default",
            tenant_id="tenant_cli",
            required_operators=("What", "How", "Why", "Whether/If", "How much", "Which"),
        )
    )
    client.seed_read_only_cache(
        (
            ReadOnlyMemoryEntry(
                mce_id="l3_Scientific_Fact_Verification",
                domain="Scientific_Fact_Verification",
                layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                epoch_id=0,
                schema_hash=pkt.schema_hash,
                coord=pkt.prime_profile,
                prime_profile=pkt.prime_profile,
                caki=0.84,
                content="Verified L3 Scientific Fact Verification & empirical grounding anchor.",
                packet=pkt,
            ),
        )
    )
    client.marketplace.publish_pattern(
        pattern_id="pat_l3_fact_verify",
        tenant_id="tenant_cli",
        domain="Scientific_Fact_Verification",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        caki=0.84,
        def_omega=0.02,
        p_hat_D=0.90,
        summary="Verified L3 scientific fact verification pattern.",
    )
    return client


def main(argv: Optional[List[str]] = None, client: Optional[OpenCIClient] = None) -> int:
    parser = argparse.ArgumentParser(prog="pbi-ci", description="PBI v2.0.0 OpenCI Tier-4 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser("query", help="Run a Search-First Tier-4 query")
    p_q.add_argument("text", help="Natural-language query text")
    p_q.add_argument("--profile", default="default", help="RequirementProfile ID")
    p_q.add_argument("--miss", action="store_true", help="Force escalation path")

    p_f = sub.add_parser("friction", help="Emit L4FrictionEvent strictly to OpenDC")
    p_f.add_argument("--profile", default="default", help="RequirementProfile ID")
    p_f.add_argument("--query", default="Exogenous observation", help="Associated query")
    p_f.add_argument("--provenance", default="EXOGENOUS_REALITY_OUTCOME", help="ProvenanceTag value")
    p_f.add_argument("--outcome", required=True, help="Observed outcome text")
    p_f.add_argument("--pattern-id", default=None, help="Optional WisdomMarketplace pattern ID for attribution")

    p_m = sub.add_parser("market", help="WisdomMarketplace operations")
    m_sub = p_m.add_subparsers(dest="market_cmd", required=True)
    p_ml = m_sub.add_parser("list", help="List certified patterns ranked by P_wisdom [bits/s]")
    p_ml.add_argument("--domain", default=None, help="Optional domain filter")

    args = parser.parse_args(argv)
    ci = client or build_standalone_cli_client()

    if args.command == "query":
        res = ci.query(query_text=args.text, profile_id=args.profile, force_miss=bool(args.miss))
        out: Dict[str, Any] = {
            "request_id": res.request_id,
            "confirmed": res.confirmed,
            "abstained": res.abstained,
            "speed_path": res.speed_path,
            "resolved_tier": res.resolved_tier,
            "underlying_tier": res.underlying_tier,
            "hf_calls_used": res.hf_calls_used,
            "is_phenomenal_qualia": res.is_phenomenal_qualia,
            "answer_text": res.answer_text,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "friction":
        res = ci.emit_friction(
            profile_id=args.profile,
            query_text=args.query,
            observed_outcome=args.outcome,
            provenance=ProvenanceTag(args.provenance),
            attributed_pattern_id=args.pattern_id,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "market" and args.market_cmd == "list":
        patterns = ci.marketplace.query_patterns(domain=args.domain, certified_only=True)
        payload = [
            {
                "pattern_id": it.pattern_id,
                "tenant_id": it.tenant_id,
                "domain": it.domain,
                "caki": it.caki,
                "p_wisdom_bits_per_s": it.p_wisdom_bits_per_s,
                "attribution_credits": it.attribution_credits,
            }
            for it in patterns
        ]
        print(json.dumps({"count": len(payload), "patterns": payload}, indent=2))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
