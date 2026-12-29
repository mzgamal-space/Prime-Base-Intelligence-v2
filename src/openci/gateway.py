"""
gateway.py — Optional Lightweight FastAPI Commercial Wrapper for OpenCI (Tier 4)
================================================================================
Exposes REST endpoints backed strictly by OpenCIClient:
  - GET  /v2/health
  - POST /v2/query
  - POST /v2/friction
  - GET  /v2/marketplace/patterns
"""

from __future__ import annotations

from typing import Any, List, Optional

from openci.client import OpenCIClient
from prime_bus.schemas import ProvenanceTag

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    HAS_FASTAPI = True
except Exception:  # pragma: no cover - optional dependency
    FastAPI = None  # type: ignore
    HTTPException = Exception  # type: ignore
    BaseModel = object  # type: ignore
    HAS_FASTAPI = False


if HAS_FASTAPI:

    class QueryHTTPRequest(BaseModel):
        query_text: str
        profile_id: str = "default"
        candidate_domain: Optional[str] = None
        force_miss: bool = False
        required_predicates: List[str] = []
        model_profile: str = "default"
        max_new_tokens: int = 16

    class FrictionHTTPRequest(BaseModel):
        profile_id: str = "default"
        query_text: str
        observed_outcome: str
        provenance: str = "EXOGENOUS_REALITY_OUTCOME"
        session_id: str = "http_sess"
        active_operators: List[str] = ["What"]
        synthetic_lineage_id: Optional[str] = None
        measured_def_omega: float = 0.02
        chi_contra_signal: float = 0.0
        attributed_pattern_id: Optional[str] = None
        contributor_id: str = "http_contributor"


def create_openci_app(client: OpenCIClient) -> Any:
    """Create a FastAPI ASGI application wrapping an initialized OpenCIClient."""
    if not HAS_FASTAPI or FastAPI is None:
        raise ImportError("fastapi and pydantic are required for create_openci_app.")

    app = FastAPI(title="PBI v2.0.0 OpenCI Tier-4 Gateway", version="2.0.0a1")

    @app.get("/v2/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "openci",
            "version": "2.0.0a1",
            "registered_profiles": [p.profile_id for p in client.list_profiles()],
            "certified_patterns": len(client.marketplace.query_patterns(certified_only=True)),
            "max_tenant_share": client.marketplace.max_tenant_share(),
        }

    @app.post("/v2/query")
    def post_query(body: QueryHTTPRequest) -> dict[str, Any]:
        try:
            _ = client.get_profile(body.profile_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown profile '{body.profile_id}'") from exc

        res = client.query(
            query_text=body.query_text,
            profile_id=body.profile_id,
            candidate_domain=body.candidate_domain,
            force_miss=body.force_miss,
            required_predicates=tuple(body.required_predicates),
            model_profile=body.model_profile,
            max_new_tokens=body.max_new_tokens,
        )
        return {
            "request_id": res.request_id,
            "query_text": res.query_text,
            "profile_id": res.profile_id,
            "confirmed": res.confirmed,
            "abstained": res.abstained,
            "abstention_reason": res.abstention_reason,
            "speed_path": res.speed_path,
            "confirm_latency_ms": res.confirm_latency_ms,
            "resolved_tier": res.resolved_tier,
            "underlying_tier": res.underlying_tier,
            "answer_text": res.answer_text,
            "caki_verified": res.caki_verified,
            "hf_calls_used": res.hf_calls_used,
            "escalated_via_opendc": res.escalated_via_opendc,
            "is_phenomenal_qualia": res.is_phenomenal_qualia,
            "delegation_count": len(res.delegation_certs),
            "human_signoff_cert_id": res.human_signoff_cert_id,
        }

    @app.post("/v2/friction")
    def post_friction(body: FrictionHTTPRequest) -> dict[str, Any]:
        try:
            prov = ProvenanceTag(body.provenance)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid provenance '{body.provenance}'") from exc

        return client.emit_friction(
            profile_id=body.profile_id,
            query_text=body.query_text,
            observed_outcome=body.observed_outcome,
            provenance=prov,
            session_id=body.session_id,
            active_operators=tuple(body.active_operators),
            synthetic_lineage_id=body.synthetic_lineage_id,
            measured_def_omega=body.measured_def_omega,
            chi_contra_signal=body.chi_contra_signal,
            attributed_pattern_id=body.attributed_pattern_id,
            contributor_id=body.contributor_id,
        )

    @app.get("/v2/marketplace/patterns")
    def list_patterns(domain: Optional[str] = None, certified_only: bool = True) -> dict[str, Any]:
        listings = client.marketplace.query_patterns(domain=domain, certified_only=certified_only)
        return {
            "count": len(listings),
            "max_tenant_share": client.marketplace.max_tenant_share(),
            "patterns": [
                {
                    "pattern_id": it.pattern_id,
                    "tenant_id": it.tenant_id,
                    "domain": it.domain,
                    "layer": it.layer.name,
                    "caki": it.caki,
                    "p_wisdom_bits_per_s": it.p_wisdom_bits_per_s,
                    "def_omega": it.def_omega,
                    "p_hat_D": it.p_hat_D,
                    "certified": it.certified,
                    "attribution_credits": it.attribution_credits,
                    "summary": it.summary,
                }
                for it in listings
            ],
        }

    return app
