"""
Gate 6 Verification Suite — OpenCI Tier-4 Search-First (<1 ms hit + escalated miss),
Anti-Weakening Invariant (0.0% Tier 2/3 rigidity & Tier 1-3 weakening), Pillar-8
WisdomMarketplace (CoEx <= 0.8929, P_wisdom [bits/s], exogenous friction attribution),
FastAPI Gateway + `pbi-ci` CLI Smoke, 4-Model E2E Parity across InProcessBus /
MultiprocessIPCBus / HTTPJSONBus, and Complete 6-Package Import DAG Hygiene.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest

from openci import (
    HAS_FASTAPI,
    OpenCIClient,
    ReadOnlyMemoryEntry,
    RequirementProfile,
    WisdomMarketplace,
    create_openci_app,
)
from openci.cli import main as openci_cli_main
from opendc import (
    ExplicitTestSignOffProvider,
    ModelProfileEntry,
    OpenDCGovernor,
    SimulatedAttentionAdapter,
)
from opendi import OpenDIEngine
from opengi import OpenGIEngine
from pbi_kernel import (
    DEFAULT_V_INF_8,
    ExecutionTier,
    KnowledgeLayer,
)
from prime_bus import (
    BusAirGapViolationError,
    BusEndpoint,
    BusEnvelope,
    HTTPJSONBus,
    InProcessBus,
    L4FrictionEvent,
    MessageKind,
    MultiprocessIPCBus,
    ProvenanceTag,
    TwoSpeedConfirmRequest,
    serialize_envelope,
)

# ---------------------------------------------------------------------------
# Top-level pickle-safe IPC worker hooks for MultiprocessIPCBus E2E test
# ---------------------------------------------------------------------------
_IPC_GI: OpenGIEngine | None = None
_IPC_DI: OpenDIEngine | None = None
_IPC_DC: OpenDCGovernor | None = None


def _ipc_worker_gi(env: BusEnvelope):
    global _IPC_GI
    if _IPC_GI is None:
        _IPC_GI = OpenGIEngine()
    out = _IPC_GI.handle_bus_envelope(env)
    return out


def _ipc_worker_di(env: BusEnvelope):
    global _IPC_DI
    if _IPC_DI is None:
        _IPC_DI = OpenDIEngine()
    return _IPC_DI.handle_bus_envelope(env)


def _ipc_worker_dc(env: BusEnvelope):
    global _IPC_DC
    if _IPC_DC is None:
        sim = SimulatedAttentionAdapter(vocab_size=256, scenario="grounded", semantic_targets={10, 11, 12, 13, 14}, seed=42)
        profiles = np.full((256, 5), 0.92, dtype=np.float32)
        _IPC_DC = OpenDCGovernor(human_signoff_required=False)
        _IPC_DC.hf_mask.register_profile(
            ModelProfileEntry(profile_name="default", adapter=sim, token_prime_profiles=profiles, qca_clusters=8)
        )
    return _IPC_DC.handle_bus_envelope(env)


def _wire_four_models(
    bus,
    human_signoff_required: bool = False,
    signoff_provider=None,
):
    gi = OpenGIEngine()
    di = OpenDIEngine()
    dc = OpenDCGovernor(
        human_signoff_required=human_signoff_required,
        signoff_provider=signoff_provider,
    )
    sim = SimulatedAttentionAdapter(vocab_size=256, scenario="grounded", semantic_targets={10, 11, 12, 13, 14}, seed=42)
    profiles = np.full((256, 5), 0.92, dtype=np.float32)
    dc.hf_mask.register_profile(
        ModelProfileEntry(profile_name="default", adapter=sim, token_prime_profiles=profiles, qca_clusters=8)
    )
    gi.attach_to_bus(bus)
    di.attach_to_bus(bus)
    dc.attach_to_bus(bus)

    ci = OpenCIClient(bus=bus)
    profile = RequirementProfile(
        profile_id="req_std",
        tenant_id="tenant_alpha",
        required_operators=("How", "What", "Why", "Should/Ought"),
        domain_pack="general",
    )
    ci.register_profile(profile)

    # Seed OpenCI's READ-ONLY mirror directly from OpenDI's L2-L3 anchors (no write path)
    ro_entries = []
    for obj in di.mass_store.all_anchors():
        pkt = di.mass_store.get_packet(obj.mce_id)
        sh = di.mass_store.get_schema_hash(obj.mce_id)
        if pkt is not None and sh is not None:
            ro_entries.append(
                ReadOnlyMemoryEntry(
                    mce_id=obj.mce_id,
                    domain=obj.domain,
                    layer=obj.layer,
                    epoch_id=obj.epoch_id,
                    schema_hash=sh,
                    coord=(
                        float(pkt.prime_profile[0]),
                        float(pkt.prime_profile[1]),
                        float(pkt.prime_profile[2]),
                        float(pkt.prime_profile[3]),
                        float(pkt.prime_profile[4]),
                    ),
                    prime_profile=pkt.prime_profile,
                    caki=obj.caki,
                    content=obj.content,
                    packet=pkt,
                )
            )
    ci.seed_read_only_cache(ro_entries)
    return gi, di, dc, ci


def test_gate6_tier4_requirement_profile_anti_weakening_and_zero_rigidity():
    bus = InProcessBus()
    _, _, dc_strict, ci_strict = _wire_four_models(
        bus,
        human_signoff_required=True,
        signoff_provider=ExplicitTestSignOffProvider(approve_all=False),
    )
    prof = ci_strict.get_profile("req_std")

    archetypes = (
        ("Why does Kirchhoff balance minimize dissipation?", ExecutionTier.TIER2_GRADED, False, True),
        ("What if boundary constraints shift suddenly?", ExecutionTier.TIER2_GRADED, False, True),
        ("When does phase transition activate?", ExecutionTier.TIER2_GRADED, False, True),
        ("Where in Hilbert orthant does flow stabilize?", ExecutionTier.TIER2_GRADED, False, True),
        ("How does Banach contraction converge?", ExecutionTier.TIER1_STRICT, True, False),
        ("What is CAKI?", ExecutionTier.TIER1_STRICT, True, False),
        ("How much entropy does deletion dissipate?", ExecutionTier.TIER1_STRICT, True, False),
        ("Which candidate preserves optimality?", ExecutionTier.TIER1_STRICT, True, False),
        ("Whether/If contraction holds globally?", ExecutionTier.TIER1_STRICT, True, False),
        ("Who authorizes high-stakes clinical release?", ExecutionTier.TIER3_BOUNDARY_ONLY, False, False),
        ("Should/Ought we override human review?", ExecutionTier.TIER3_BOUNDARY_ONLY, False, False),
    )

    rigidity_violations = 0
    weakening_violations = 0
    for q_txt, exp_tier, exp_fast, exp_reg in archetypes:
        audit = ci_strict.scope_evaluator.evaluate(q_txt, prof)
        assert audit.routing.tier == ExecutionTier.TIER4_REQUIREMENT_SCOPED
        assert len(audit.out_of_scope_delegations) == 7
        if not audit.preserves_underlying_tier:
            weakening_violations += 1
        if audit.routing.underlying_strictness_tier != exp_tier:
            weakening_violations += 1
        if exp_tier in (ExecutionTier.TIER2_GRADED, ExecutionTier.TIER3_BOUNDARY_ONLY) and audit.routing.allow_exact_fast_path:
            rigidity_violations += 1
        assert audit.routing.allow_exact_fast_path is exp_fast
        assert audit.routing.require_reg_residual_check is exp_reg

    assert weakening_violations == 0
    assert rigidity_violations == 0

    # Strict Tier-3 Should/Ought under Tier-4 scoping CANNOT weaken strict human Ê sign-off
    res_t3 = ci_strict.query("Should/Ought we authorize autonomous override?", profile_id="req_std")
    assert res_t3.abstained is True
    assert "REJECTED_SOVEREIGNTY_BOUNDARY" in res_t3.abstention_reason


def test_gate6_search_first_fast_path_under_1ms_and_escalated_hf_mask_miss():
    bus = InProcessBus()
    _, di, _, ci = _wire_four_models(bus, human_signoff_required=False)

    # 1. Exact L3 memory hit -> < 1 ms FAST_PATH_EXACT with 0 HF calls
    _ = ci.query("What is verified empirical grounding?", profile_id="req_std", candidate_domain="Scientific_Fact_Verification")
    res_hit = ci.query("What is verified empirical grounding?", profile_id="req_std", candidate_domain="Scientific_Fact_Verification")
    assert res_hit.confirmed is True
    assert res_hit.abstained is False
    assert res_hit.speed_path == "FAST_PATH_EXACT"
    assert res_hit.hf_calls_used == 0
    assert res_hit.escalated_via_opendc is False
    assert res_hit.confirm_latency_ms < 1.0

    # 2. Memory miss -> OpenCI -> OpenDC -> OpenDI -> OpenGI + DualLayerHFMask -> PGSA=SAFE
    res_miss = ci.query(
        "Why does contraction limit runaway drift?",
        profile_id="req_std",
        force_miss=True,
    )
    assert res_miss.confirmed is True
    assert res_miss.abstained is False
    assert res_miss.speed_path == "DEEP_ESCALATED"
    assert res_miss.escalated_via_opendc is True
    assert res_miss.hf_calls_used == 1
    assert res_miss.is_phenomenal_qualia is False

    # 3. Direct OpenCI -> OpenDI / OpenGI writes strictly blocked
    bad_friction = L4FrictionEvent(
        event_id="fr_bypass",
        timestamp_utc="2026-12-29T03:10:00Z",
        session_id="s_bad",
        requirement_profile_id="req_std",
        query_text="Bypass",
        active_operators=("What",),
        observed_outcome="Unauthorized write",
        provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        synthetic_lineage_id=None,
        measured_def_omega=0.01,
        chi_contra_signal=0.0,
    )
    with pytest.raises(BusAirGapViolationError):
        bus.send(BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDI, MessageKind.L4_FRICTION_EVENT, bad_friction))
    with pytest.raises(BusAirGapViolationError):
        bus.send(BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENGI, MessageKind.L4_FRICTION_EVENT, bad_friction))


def test_gate6_pillar8_wisdom_marketplace_coex_and_friction_attribution():
    bus = InProcessBus()
    _, di, dc, ci = _wire_four_models(bus, human_signoff_required=False)
    mkt = ci.marketplace

    # Tenant B seeds 1 certified pattern, Tenant A publishes 8 (share = 8/9 = 0.8889 <= 0.8929)
    b1 = mkt.publish_pattern(
        pattern_id="pat_b_1",
        tenant_id="tenant_b",
        domain="Physics",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        caki=0.81,
        def_omega=0.02,
        p_hat_D=0.88,
        c_problem_bits=256.0,
        elapsed_s=0.05,
    )
    assert b1.certified is True
    for i in range(8):
        p = mkt.publish_pattern(
            pattern_id=f"pat_a_{i}",
            tenant_id="tenant_a",
            domain="Genomics" if i % 2 == 0 else "Physics",
            layer=KnowledgeLayer.L3_CROSS_DOMAIN,
            caki=0.82 + 0.005 * i,
            def_omega=0.01,
            p_hat_D=0.90,
            c_problem_bits=256.0 + 16.0 * i,
            elapsed_s=0.05,
        )
        assert p.certified is True

    assert mkt.max_tenant_share() <= DEFAULT_V_INF_8

    # Tenant A attempts 9th pattern (would hit 9/10 = 0.90 > v_inf = 0.8929) -> CoEx blocked
    blocked_p = mkt.publish_pattern(
        pattern_id="pat_a_monopoly",
        tenant_id="tenant_a",
        domain="Physics",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        caki=0.87,
        def_omega=0.01,
        p_hat_D=0.92,
    )
    assert blocked_p.certified is False
    assert blocked_p.coex_blocked is True
    assert mkt.max_tenant_share() <= DEFAULT_V_INF_8

    # Query ordering strictly by P_wisdom [bits/s] descending
    ranked = mkt.query_patterns(certified_only=True)
    assert len(ranked) == 9
    assert ranked[0].p_wisdom_bits_per_s >= ranked[1].p_wisdom_bits_per_s

    # Exogenous reality outcome flows OpenCI -> OpenDC -> OpenDI & earns attribution credit
    exo = ci.emit_friction(
        profile_id="req_std",
        query_text="What does calorimeter confirm?",
        observed_outcome="Confirmed energy conservation within 0.01%.",
        provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        attributed_pattern_id="pat_a_0",
        contributor_id="lab_sensor_01",
    )
    assert exo["admitted_to_opendi"] is True
    assert exo["forwarded_to_opendi"] is True
    assert exo["attribution_credited"] is True
    assert any(it.pattern_id == "pat_a_0" and it.attribution_credits > 0.0 for it in mkt.query_patterns())

    # AI_GENERATED loop blocked by OpenDC Theorem 7B and earns 0 credit
    ai_res = ci.emit_friction(
        profile_id="req_std",
        query_text="Self loop",
        observed_outcome="Synthetic repetition",
        provenance=ProvenanceTag.AI_GENERATED,
        synthetic_lineage_id="gen_42",
        attributed_pattern_id="pat_a_0",
    )
    assert ai_res["admitted_to_opendi"] is False
    assert ai_res["theorem_7b_blocked"] is True
    assert ai_res["attribution_credited"] is False


def test_gate6_fastapi_gateway_and_pbi_ci_cli_smoke():
    assert HAS_FASTAPI is True
    from fastapi.testclient import TestClient

    bus = InProcessBus()
    _, _, _, ci = _wire_four_models(bus, human_signoff_required=False)
    ci.marketplace.publish_pattern(
        pattern_id="pat_gw_1",
        tenant_id="tenant_gw",
        domain="Scientific_Fact_Verification",
        layer=KnowledgeLayer.L3_CROSS_DOMAIN,
        caki=0.84,
        def_omega=0.02,
        p_hat_D=0.90,
        summary="Certified Scientific Fact anchor",
    )

    app = create_openci_app(ci)
    client = TestClient(app)

    r_hp = client.get("/v2/health")
    assert r_hp.status_code == 200
    assert r_hp.json()["status"] == "ok"

    # Fast-path hit
    r_hit = client.post(
        "/v2/query",
        json={
            "query_text": "What is verified empirical grounding?",
            "profile_id": "req_std",
            "candidate_domain": "Scientific_Fact_Verification",
        },
    )
    assert r_hit.status_code == 200
    assert r_hit.json()["speed_path"] == "FAST_PATH_EXACT"
    assert r_hit.json()["hf_calls_used"] == 0

    # Escalated miss
    r_miss = client.post(
        "/v2/query",
        json={"query_text": "Why does drift stay bounded?", "profile_id": "req_std", "force_miss": True},
    )
    assert r_miss.status_code == 200
    assert r_miss.json()["speed_path"] == "DEEP_ESCALATED"
    assert r_miss.json()["escalated_via_opendc"] is True
    assert r_miss.json()["is_phenomenal_qualia"] is False

    # Exogenous friction vs AI_GENERATED
    r_fr_ok = client.post(
        "/v2/friction",
        json={
            "profile_id": "req_std",
            "query_text": "What did measurement show?",
            "observed_outcome": "Exact conservation verified",
            "provenance": "EXOGENOUS_REALITY_OUTCOME",
            "attributed_pattern_id": "pat_gw_1",
        },
    )
    assert r_fr_ok.status_code == 200
    assert r_fr_ok.json()["admitted_to_opendi"] is True
    assert r_fr_ok.json()["attribution_credited"] is True

    r_fr_ai = client.post(
        "/v2/friction",
        json={
            "profile_id": "req_std",
            "query_text": "AI text",
            "observed_outcome": "Synthetic",
            "provenance": "AI_GENERATED",
            "synthetic_lineage_id": "synth_1",
            "attributed_pattern_id": "pat_gw_1",
        },
    )
    assert r_fr_ai.status_code == 200
    assert r_fr_ai.json()["admitted_to_opendi"] is False
    assert r_fr_ai.json()["theorem_7b_blocked"] is True

    r_mkt = client.get("/v2/marketplace/patterns")
    assert r_mkt.status_code == 200
    assert r_mkt.json()["count"] >= 1

    # pbi-ci CLI smoke (direct python invocations + standalone subprocess)
    assert openci_cli_main(["query", "--profile", "req_std", "What is grounded truth?"], client=ci) == 0
    assert openci_cli_main(
        ["friction", "--profile", "req_std", "--outcome", "Calibrated assay", "--pattern-id", "pat_gw_1"],
        client=ci,
    ) == 0
    assert openci_cli_main(["market", "list"], client=ci) == 0

    proc = subprocess.run(
        [sys.executable, "-m", "openci.cli", "market", "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["count"] >= 1


def test_gate6_end_to_end_4models_across_inprocess_ipc_and_http_buses():
    # 1. InProcessBus full 4-model E2E
    inproc = InProcessBus()
    _, _, _, ci_in = _wire_four_models(inproc, human_signoff_required=False)
    r1 = ci_in.query("What is grounded verification?", profile_id="req_std", candidate_domain="Scientific_Fact_Verification")
    r2 = ci_in.query("Why does contraction bound hallucinations?", profile_id="req_std", force_miss=True)
    assert r1.speed_path == "FAST_PATH_EXACT"
    assert r2.speed_path == "DEEP_ESCALATED" and r2.confirmed is True

    # 2. HTTPJSONBus full 4-model E2E + server-side Air-Gap HTTP 403 block
    with HTTPJSONBus() as http_bus:
        _, _, _, ci_http = _wire_four_models(http_bus, human_signoff_required=False)
        h1 = ci_http.query("What is grounded verification?", profile_id="req_std", candidate_domain="Scientific_Fact_Verification")
        h2 = ci_http.query("Why does contraction bound hallucinations?", profile_id="req_std", force_miss=True)
        h3 = ci_http.emit_friction(
            profile_id="req_std",
            query_text="Calorimetry",
            observed_outcome="Zero contradiction",
            provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        )
        assert h1.speed_path == "FAST_PATH_EXACT" and h1.confirmed is True
        assert h2.speed_path == "DEEP_ESCALATED" and h2.confirmed is True
        assert h3["admitted_to_opendi"] is True and h3["forwarded_to_opendi"] is True

        sample_entry = next(iter(ci_http._ro_cache.values()))
        bad_env = BusEnvelope(
            BusEndpoint.OPENCI,
            BusEndpoint.OPENDI,
            MessageKind.L4_FRICTION_EVENT,
            L4FrictionEvent(
                event_id="raw_http_bad",
                timestamp_utc="2026-12-29T03:15:00Z",
                session_id="s_raw",
                requirement_profile_id="req_std",
                query_text="Q",
                active_operators=("What",),
                observed_outcome="Bad",
                provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
                synthetic_lineage_id=None,
                measured_def_omega=0.0,
                chi_contra_signal=0.0,
            ),
        )
        raw_req = urllib.request.Request(
            url=f"{http_bus.base_url}/prime-bus/dispatch",
            data=serialize_envelope(bad_env),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(raw_req, timeout=5.0)
        assert exc.value.code == 403
        assert sample_entry.schema_hash == sample_entry.packet.schema_hash

    # 3. MultiprocessIPCBus across distinct OS worker processes (OpenGI, OpenDI, OpenDC PIDs)
    with MultiprocessIPCBus() as ipc:
        ipc.subscribe(BusEndpoint.OPENGI, _ipc_worker_gi)
        ipc.subscribe(BusEndpoint.OPENDI, _ipc_worker_di)
        ipc.subscribe(BusEndpoint.OPENDC, _ipc_worker_dc)

        ci_ipc = OpenCIClient(bus=ipc)
        ci_ipc.register_profile(
            RequirementProfile(
                profile_id="req_std",
                tenant_id="tenant_ipc",
                required_operators=("How", "What", "Why", "Should/Ought"),
            )
        )
        ref_di = OpenDIEngine()
        ref_obj = ref_di.mass_store.get_anchor("l3_Scientific_Fact_Verification")
        ref_pkt = ref_di.mass_store.get_packet("l3_Scientific_Fact_Verification")
        ref_hash = ref_di.mass_store.get_schema_hash("l3_Scientific_Fact_Verification")
        assert ref_obj is not None and ref_pkt is not None and ref_hash is not None
        ci_ipc.seed_read_only_cache(
            (
                ReadOnlyMemoryEntry(
                    mce_id=ref_obj.mce_id,
                    domain=ref_obj.domain,
                    layer=ref_obj.layer,
                    epoch_id=ref_obj.epoch_id,
                    schema_hash=ref_hash,
                    coord=ref_pkt.prime_profile,
                    prime_profile=ref_pkt.prime_profile,
                    caki=ref_obj.caki,
                    content=ref_obj.content,
                    packet=ref_pkt,
                ),
            )
        )

        # Hit OpenDI IPC worker
        ipc_hit = ci_ipc.query("What is verified empirical grounding?", profile_id="req_std", candidate_domain="Scientific_Fact_Verification")
        assert ipc_hit.speed_path == "FAST_PATH_EXACT" and ipc_hit.confirmed is True

        # Hit OpenDC IPC worker (escalation & friction)
        ipc_miss = ci_ipc.query("Why does contraction preserve stability?", profile_id="req_std", force_miss=True)
        assert ipc_miss.confirmed is True and ipc_miss.speed_path == "DEEP_ESCALATED"

        # Hit OpenGI IPC worker directly from OpenDI endpoint
        _ = ipc.send(
            BusEnvelope(
                source=BusEndpoint.OPENDI,
                target=BusEndpoint.OPENGI,
                kind=MessageKind.ANALOGY_TRANSPORT_REQ,
                payload=ref_pkt,
            )
        )

        pid_by_target = {rec.target: rec.worker_pid for rec in ipc.audit_log() if rec.allowed}
        pids = {pid_by_target[BusEndpoint.OPENGI], pid_by_target[BusEndpoint.OPENDI], pid_by_target[BusEndpoint.OPENDC]}
        assert os.getpid() not in pids
        assert len(pids) == 3


def test_gate6_complete_6_package_import_dag_hygiene():
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    rules = {
        "pbi_kernel": ("prime_bus", "opengi", "opendi", "openci", "opendc", "torch", "transformers"),
        "prime_bus": ("opengi", "opendi", "openci", "opendc", "torch", "transformers"),
        "opengi": ("opendc", "opendi", "openci", "torch", "transformers"),
        "opendi": ("opengi", "openci", "opendc", "torch", "transformers"),
        "openci": ("opengi", "opendi", "opendc", "torch", "transformers"),
        "opendc": ("opengi", "opendi", "openci"),
    }

    for pkg, forbidden in rules.items():
        for py_file in (src_root / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(forbidden), (
                        f"DAG violation in {py_file}: imports '{node.module}'"
                    )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(forbidden), (
                            f"DAG violation in {py_file}: imports '{alias.name}'"
                        )
