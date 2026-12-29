"""
Gate 2 Verification Suite — prime_bus Wire Protocol, Hard Air-Gap Firewall,
Stratification Guard, 100 Scalar-Collision Traps, O/J/P Malformed Rejections,
<1 ms TwoSpeedConfirm Fast Path, and Transport Parity (InProcess / MultiprocessIPC / HTTPJSON).
"""

from __future__ import annotations

import ast
import os
import pathlib
import time
import urllib.error
import urllib.request

import pytest

from pbi_kernel.curry_howard import (
    MAX_FINITE_STEP_BUDGET,
    BoundaryRegularizer,
    ConservationClass,
    DomainTypeSignature,
    ProofTerm,
    StructuralConstraint,
    TransportStatus,
)
from pbi_kernel.fdsa import ReferenceDomain
from pbi_kernel.mce import KnowledgeLayer
from prime_bus import (
    BusAirGapViolationError,
    BusEndpoint,
    BusEnvelope,
    BusStratificationError,
    BusValidationError,
    HTTPJSONBus,
    InProcessBus,
    L3SnapshotItem,
    L3SnapshotResponse,
    L4FrictionEvent,
    MCEGatewayMetrics,
    MessageKind,
    MultiprocessIPCBus,
    PrimeAnalogyPacket,
    PrimeConfigEvolutionDelta,
    ProvenanceTag,
    TwoSpeedConfirmRequest,
    TwoSpeedConfirmResponse,
    serialize_envelope,
    serialize_packet_compact,
)


def _sample_packet(
    source: BusEndpoint = BusEndpoint.OPENGI,
    target: BusEndpoint = BusEndpoint.OPENDI,
    kind: MessageKind = MessageKind.ANALOGY_TRANSPORT_RESP,
    prime_profile: tuple[float, float, float, float, float] = (0.38, 0.30, 0.12, 0.10, 0.10),
    constraints: tuple[str, ...] = ("kirchhoff_current_law", "energy_minimizing"),
    step_budget: int = 64,
    min_delta_t: float = 1e-6,
    universe_level: int = 1,
    epoch_id: int = 1,
    epsilon: float = 0.0,
    reg_residuals: tuple[str, ...] = (),
) -> PrimeAnalogyPacket:
    return PrimeAnalogyPacket(
        packet_id="pkt_001",
        kind=kind,
        source=source,
        target=target,
        epoch_id=epoch_id,
        universe_level=universe_level,
        domain_id="Resistor_Equilibrium",
        prime_profile=prime_profile,
        conservation_class=ConservationClass.CONSERVATIVE_FLUX,
        constraints_present=constraints,
        reg_residuals=reg_residuals,
        step_budget=step_budget,
        min_delta_t=min_delta_t,
        W_D_diag=(1.9, 1.5, 0.6, 0.5, 0.5),
        W_D_full=None,
        k_D=0.35,
        D_H=1.42,
        epsilon=epsilon,
        transport_status=TransportStatus.EXACT_TRANSPORT if epsilon == 0.0 else TransportStatus.GRADED_TRANSPORT,
        mce_gateway=MCEGatewayMetrics(
            mass_m=12.0,
            complexity_c=4.0,
            entropy_def_omega=0.01,
            caki_snapshot=0.82,
        ),
        proof_ref_id="proof_Resistor_Equilibrium",
        prime_config_version="v0",
    )


def _opendi_two_speed_handler(env: BusEnvelope) -> TwoSpeedConfirmResponse:
    t0 = time.perf_counter()
    req: TwoSpeedConfirmRequest = env.payload
    pkt = req.analogy_packet
    is_fast = (
        req.candidate_layer <= int(KnowledgeLayer.L3_CROSS_DOMAIN)
        and req.candidate_epoch_id == 1
        and req.candidate_schema_hash == pkt.schema_hash
        and pkt.epsilon == 0.0
        and len(pkt.reg_residuals) == 0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return TwoSpeedConfirmResponse(
        request_id=req.request_id,
        confirmed=is_fast,
        speed_path="FAST_PATH_EXACT" if is_fast else "DEEP_ESCALATED",
        confirm_latency_ms=elapsed_ms,
        resolved_tier="TIER1_STRICT",
        caki_verified=pkt.mce_gateway.caki_snapshot,
        reg_residuals=pkt.reg_residuals,
    )


def _opendc_friction_ack(env: BusEnvelope) -> dict:
    return {"accepted": True, "event_id": env.payload.event_id, "worker_pid": os.getpid()}


def test_airgap_acl_blocks_all_direct_ci_writes_across_all_transports():
    pkt = _sample_packet(source=BusEndpoint.OPENCI, target=BusEndpoint.OPENDI, kind=MessageKind.CURATED_UPDATE_PUSH)
    friction = L4FrictionEvent(
        event_id="fr_001",
        timestamp_utc="2026-12-28T20:00:00Z",
        session_id="sess_1",
        requirement_profile_id="prof_genomics",
        query_text="Why does HBB splicing fail?",
        active_operators=("Why",),
        observed_outcome="Intron retention verified.",
        provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        synthetic_lineage_id=None,
        measured_def_omega=0.02,
        chi_contra_signal=0.0,
    )
    evo = PrimeConfigEvolutionDelta(
        evolution_id="evo_bad",
        from_version="v0",
        to_version="v1",
        source_l3_epoch_id=1,
        domain_id="Genomics",
        new_packet=_sample_packet(),
        chi_contra=0.0,
        p19_conflict_detected=False,
        touches_tier3_boundary=False,
        requires_opendc_signoff=False,
    )

    forbidden_envelopes = [
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDI, MessageKind.L4_FRICTION_EVENT, friction),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDI, MessageKind.CURATED_UPDATE_PUSH, friction),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDI, MessageKind.PRIME_EVOLUTION_DELTA, evo),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDI, MessageKind.HF_MASK_REQ, pkt),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENGI, MessageKind.L4_FRICTION_EVENT, friction),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENGI, MessageKind.ANALOGY_TRANSPORT_REQ, pkt),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENGI, MessageKind.PRIME_EVOLUTION_DELTA, evo),
        BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDC, MessageKind.HF_MASK_REQ, pkt),
    ]

    inproc = InProcessBus()
    inproc.subscribe(BusEndpoint.OPENDI, _opendi_two_speed_handler)
    inproc.subscribe(BusEndpoint.OPENDC, _opendc_friction_ack)

    for env in forbidden_envelopes:
        with pytest.raises(BusAirGapViolationError):
            inproc.send(env)

    # Allowed OPENCI -> OPENDC L4_FRICTION_EVENT succeeds cleanly
    ack = inproc.send(BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDC, MessageKind.L4_FRICTION_EVENT, friction))
    assert ack["accepted"] is True

    # Verify MultiprocessIPCBus (separate OS process PID) and HTTPJSONBus enforce identical ACLs
    with MultiprocessIPCBus() as ipc:
        ipc.subscribe(BusEndpoint.OPENDI, _opendi_two_speed_handler)
        ipc.subscribe(BusEndpoint.OPENDC, _opendc_friction_ack)
        for env in forbidden_envelopes:
            with pytest.raises(BusAirGapViolationError):
                ipc.send(env)

        ipc_ack = ipc.send(BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDC, MessageKind.L4_FRICTION_EVENT, friction))
        assert ipc_ack["accepted"] is True
        assert ipc_ack["worker_pid"] != os.getpid()

    with HTTPJSONBus() as http_bus:
        http_bus.subscribe(BusEndpoint.OPENDI, _opendi_two_speed_handler)
        http_bus.subscribe(BusEndpoint.OPENDC, _opendc_friction_ack)
        for env in forbidden_envelopes:
            with pytest.raises(BusAirGapViolationError):
                http_bus.send(env)

        # Also prove server-side HTTP POST blocks raw client attempts bypassing HTTPJSONBus.send()
        raw_bad = serialize_envelope(forbidden_envelopes[0])
        req = urllib.request.Request(
            url=f"{http_bus.base_url}/prime-bus/dispatch",
            data=raw_bad,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5.0)
        assert exc_info.value.code == 403
        assert exc_info.value.headers.get("X-PrimeBus-Error") == "BusAirGapViolationError"

        http_ack = http_bus.send(
            BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDC, MessageKind.L4_FRICTION_EVENT, friction)
        )
        assert http_ack["accepted"] is True


def test_stratification_theorem7b_and_opengi_conflict_guards():
    bus = InProcessBus()
    bus.subscribe(BusEndpoint.OPENGI, lambda env: env.payload)
    bus.subscribe(BusEndpoint.OPENDI, lambda env: env.payload)

    # 1. Stratification error: sending L4 draft or current epoch >= t to OpenGI
    l4_bad = L3SnapshotResponse(
        requested_up_to_epoch=1,
        current_synthesis_epoch=2,
        items=(
            L3SnapshotItem(
                mce_id="l4_draft",
                layer=int(KnowledgeLayer.L4_USER_BRANCH),
                domain="Physics",
                epoch_id=1,
                mass=1.0,
                complexity=1.0,
                prime_profile=(0.2, 0.2, 0.2, 0.2, 0.2),
                def_omega=0.05,
                caki=0.70,
                schema_hash="abc",
            ),
        ),
    )
    with pytest.raises(BusStratificationError):
        bus.send(BusEnvelope(BusEndpoint.OPENDI, BusEndpoint.OPENGI, MessageKind.L3_SNAPSHOT_READ_RESP, l4_bad, current_synthesis_epoch=2))

    epoch_bad = L3SnapshotResponse(
        requested_up_to_epoch=2,
        current_synthesis_epoch=2,
        items=(
            L3SnapshotItem(
                mce_id="l3_future",
                layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
                domain="Physics",
                epoch_id=2,
                mass=5.0,
                complexity=3.0,
                prime_profile=(0.2, 0.2, 0.2, 0.2, 0.2),
                def_omega=0.01,
                caki=0.82,
                schema_hash="def",
            ),
        ),
    )
    with pytest.raises(BusStratificationError):
        bus.send(BusEnvelope(BusEndpoint.OPENDI, BusEndpoint.OPENGI, MessageKind.L3_SNAPSHOT_READ_RESP, epoch_bad, current_synthesis_epoch=2))

    # Valid stratified L3 epoch t-1 succeeds
    good_snap = L3SnapshotResponse(
        requested_up_to_epoch=1,
        current_synthesis_epoch=2,
        items=(
            L3SnapshotItem(
                mce_id="l3_closed",
                layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
                domain="Physics",
                epoch_id=1,
                mass=5.0,
                complexity=3.0,
                prime_profile=(0.2, 0.2, 0.2, 0.2, 0.2),
                def_omega=0.01,
                caki=0.82,
                schema_hash="ok1",
            ),
        ),
    )
    res_snap = bus.send(BusEnvelope(BusEndpoint.OPENDI, BusEndpoint.OPENGI, MessageKind.L3_SNAPSHOT_READ_RESP, good_snap, current_synthesis_epoch=2))
    assert len(res_snap.items) == 1

    # 2. Theorem 7B filter blocks AI_GENERATED push from OpenDC -> OpenDI
    ai_event = L4FrictionEvent(
        event_id="fr_ai",
        timestamp_utc="2026-12-28T20:00:00Z",
        session_id="s1",
        requirement_profile_id="p1",
        query_text="Q",
        active_operators=("What",),
        observed_outcome="Synthetic self-output",
        provenance=ProvenanceTag.AI_GENERATED,
        synthetic_lineage_id="gen_99",
        measured_def_omega=0.01,
        chi_contra_signal=0.0,
    )
    with pytest.raises(BusValidationError):
        bus.send(BusEnvelope(BusEndpoint.OPENDC, BusEndpoint.OPENDI, MessageKind.CURATED_UPDATE_PUSH, ai_event))

    # 3. OpenGI conflict evolution cannot broadcast directly to OpenDI (must go to OpenDC)
    conflict_evo = PrimeConfigEvolutionDelta(
        evolution_id="evo_p19",
        from_version="v0",
        to_version="v1",
        source_l3_epoch_id=1,
        domain_id="Bio",
        new_packet=_sample_packet(),
        chi_contra=0.0,
        p19_conflict_detected=True,
        touches_tier3_boundary=False,
        requires_opendc_signoff=True,
    )
    with pytest.raises(BusValidationError):
        bus.send(BusEnvelope(BusEndpoint.OPENGI, BusEndpoint.OPENDI, MessageKind.PRIME_EVOLUTION_DELTA, conflict_evo))


def test_100_scalar_collisions_and_9_malformed_ojp_rejections():
    # A. 100 adversarial scalar-collision traps (cos >= 0.999875) -> 0.0% FP, 100% abstention
    ref_dom = ReferenceDomain("Ref_Conservative", (0.38, 0.30, 0.12, 0.10, 0.10), k_D=0.35)
    ref_sig = DomainTypeSignature(
        domain_id="Ref_Conservative",
        prime_profile=ref_dom.profile,
        universe_level=0,
        conservation_class=ConservationClass.CONSERVATIVE_FLUX,
        constraints=frozenset({StructuralConstraint("kirchhoff_law", True)}),
    )
    ref_proof = ProofTerm("proof_ref", ref_sig, ref_dom, layer=KnowledgeLayer.L2_SCIENTIFIC)
    reg = BoundaryRegularizer()

    false_positives = 0
    abstentions = 0
    min_cos = 1.0
    for i in range(100):
        eps = 1e-4 * ((i % 10) + 1)
        p_tgt = (0.38 - eps, 0.30 + eps, 0.12, 0.10, 0.10)
        tgt_sig = DomainTypeSignature(
            domain_id=f"Trap_Dissipative_{i}",
            prime_profile=p_tgt,
            universe_level=0,
            conservation_class=ConservationClass.DISSIPATIVE_STOCHASTIC,
            constraints=frozenset({StructuralConstraint("kirchhoff_law", False)}),
        )
        tr = reg.check_and_transport(ref_proof, tgt_sig, max_epsilon=0.05)
        min_cos = min(min_cos, tr.scalar_cosine)
        if tr.admissible:
            false_positives += 1
        else:
            abstentions += 1
        assert tr.status == TransportStatus.REJECTED_SCALAR_COLLISION

    assert min_cos >= 0.999875
    assert false_positives == 0
    assert abstentions == 100

    # B. 9/9 O/J/P malformed packets rejected by prime_bus wire validator (3 Order, 2 Justice, 4 Power)
    bus = InProcessBus()
    bus.subscribe(BusEndpoint.OPENDI, lambda env: env.payload)

    malformed = [
        # 3 Order (O) violations
        _sample_packet(universe_level=-1),
        _sample_packet(prime_profile=(0.5, 0.5, 0.0, 0.0, 0.5)),  # sum != 1.0
        _sample_packet(prime_profile=(0.5, 0.5, 0.0, 0.0)),       # wrong dim
        # 2 Justice (J) violations
        _sample_packet(constraints=("invariant_x", "~invariant_x")),
        _sample_packet(constraints=("safe_flux", "  ~safe_flux  ")),
        # 4 Power (P) violations
        _sample_packet(step_budget=0),
        _sample_packet(step_budget=MAX_FINITE_STEP_BUDGET),
        _sample_packet(min_delta_t=0.0),
        _sample_packet(min_delta_t=-1e-3),
    ]
    rejected = 0
    for pkt in malformed:
        with pytest.raises(BusValidationError):
            bus.send(BusEnvelope(BusEndpoint.OPENGI, BusEndpoint.OPENDI, MessageKind.ANALOGY_TRANSPORT_RESP, pkt))
        rejected += 1
    assert rejected == 9


def test_two_speed_fast_path_under_1ms_and_compact_wire_size():
    pkt = _sample_packet(source=BusEndpoint.OPENCI, target=BusEndpoint.OPENDI, kind=MessageKind.TWO_SPEED_CONFIRM_REQ)
    compact_bytes = serialize_packet_compact(pkt)
    assert len(compact_bytes) < 1024

    req = TwoSpeedConfirmRequest(
        request_id="req_fast_1",
        query_text="How does Kirchhoff equilibrium minimize energy?",
        active_operators=("How",),
        candidate_mce_id="mce_kirchhoff_l2",
        candidate_layer=int(KnowledgeLayer.L2_SCIENTIFIC),
        candidate_epoch_id=1,
        candidate_schema_hash=pkt.schema_hash,
        analogy_packet=pkt,
        requirement_profile_id="req_std",
    )

    bus = InProcessBus()
    bus.subscribe(BusEndpoint.OPENDI, _opendi_two_speed_handler)
    env = BusEnvelope(BusEndpoint.OPENCI, BusEndpoint.OPENDI, MessageKind.TWO_SPEED_CONFIRM_REQ, req)

    # Warm once, then benchmark 20 calls
    _ = bus.send(env)
    t0 = time.perf_counter()
    for _ in range(20):
        resp: TwoSpeedConfirmResponse = bus.send(env)
        assert resp.confirmed is True
        assert resp.speed_path == "FAST_PATH_EXACT"
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
    assert mean_ms < 1.0


def test_package_import_dag_hygiene():
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"

    for py_file in (src_root / "pbi_kernel").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("prime_bus", "opengi", "opendi", "openci", "opendc"))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("prime_bus", "opengi", "opendi", "openci", "opendc"))

    for py_file in (src_root / "prime_bus").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("opengi", "opendi", "openci", "opendc"))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("opengi", "opendi", "openci", "opendc"))
