"""
Gate 3 (OpenGI Half) Verification Suite — OpenGI 8-Pillar Seed v0, Symbolic Deduction,
Oracle Stopping & Missing Info (Comment 1), Stratified Epoch-(t-1) Dynamic Prime
Evolution (v0 -> v1 -> v2), P-19/Tier-3 OpenDC Escalation, and Package DAG Hygiene.
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from opendc import ExplicitTestSignOffProvider, OpenDCGovernor
from opengi import HAS_SYMPY, OpenGIEngine
from pbi_kernel import (
    DEFAULT_V_INF_8,
    ConservationClass,
    DomainTypeSignature,
    InMemoryVerifiedKnowledgeOracle,
    KnowledgeLayer,
    PeerReviewEvidenceRecord,
    StructuralConstraint,
    TransportStatus,
    compute_blind_man_excess_matrix,
    is_jdc_compliant,
    verify_cooperation_matrix_invariants,
)
from prime_bus import (
    BusEndpoint,
    BusEnvelope,
    BusStratificationError,
    InProcessBus,
    L3SnapshotItem,
    L3SnapshotResponse,
    MessageKind,
)


def test_opengi_eight_pillar_cold_start_v0_immutability():
    gi = OpenGIEngine(auto_bootstrap=False)
    v_id = gi.bootstrap_eight_pillars()
    assert v_id == "v0"
    assert gi.archive.latest_version_id == "v0"

    # 8 Pillars L0_AXIOM + 7 DEFAULT_REFERENCE_LIBRARY L1_LEXICAL = 15 immutable anchors
    proofs = gi.archive.list_proofs()
    assert len(proofs) == 15
    assert sum(1 for p in proofs if p.layer == KnowledgeLayer.L0_AXIOM) == 8
    assert verify_cooperation_matrix_invariants() is True
    _, bm = compute_blind_man_excess_matrix()
    assert bm["positive_pairs"] == 110
    assert bm["min_off_diag"] >= 0.001108
    assert round(bm["min_off_diag"], 6) >= 0.001109
    assert abs(DEFAULT_V_INF_8 - (1.0 / 1.12)) < 1e-12

    # Attempting to overwrite any v0 seed raises PermissionError
    seed_proof = gi.archive.get_proof("proof_P1_Foundations")
    with pytest.raises(PermissionError):
        gi.archive.register_proof(seed_proof)

    v0_ver = gi.archive.get_version("v0")
    with pytest.raises(PermissionError):
        gi.archive.append_version(v0_ver)


def test_opengi_symbolic_deduction_oracle_stop_and_missing_info():
    oracle = InMemoryVerifiedKnowledgeOracle(
        records=[
            PeerReviewEvidenceRecord(
                record_id="arxiv:kirchhoff_2026",
                source_type="PEER_REVIEW",
                domain_id="Resistor_Equilibrium",
                predicates_supported=frozenset({"kirchhoff_current_law", "energy_minimizing"}),
                confidence=0.96,
                verified=True,
            )
        ]
    )
    gi = OpenGIEngine(oracle=oracle)

    # 1. Exact corroborated deduction -> admissible Packet (epsilon=0, W_D > 0, no missing info)
    good_sig = DomainTypeSignature(
        domain_id="Resistor_Equilibrium",
        prime_profile=(0.38, 0.30, 0.12, 0.10, 0.10),
        universe_level=0,
        conservation_class=ConservationClass.CONSERVATIVE_FLUX,
        constraints=frozenset(
            {
                StructuralConstraint("kirchhoff_current_law", True),
                StructuralConstraint("energy_minimizing", True),
            }
        ),
    )
    pkt, missing = gi.deduce_prime_config(
        domain_id="Resistor_Equilibrium",
        target_sig=good_sig,
        requested_operators=("How",),
        required_predicates=("kirchhoff_current_law", "energy_minimizing"),
    )
    assert missing is None
    assert pkt.transport_status == TransportStatus.EXACT_TRANSPORT
    assert pkt.epsilon == 0.0
    assert all(w > 0.0 for w in pkt.W_D_diag)
    assert 0.0 < pkt.k_D < 1.0

    # Symbolic solver enforces Delta_JDC >= 0.05 even on skewed input profiles
    derived = gi.solver.optimize_prime_config((0.60, 0.10, 0.10, 0.10, 0.10), domain_mass=6.0)
    assert derived.converged is True
    assert derived.jdc_compliant is True
    assert is_jdc_compliant(np.asarray(derived.lam3), margin=0.05)

    # 2. Missing-premise detection via VerifiedKnowledgeOracle -> MissingInfoQuery emitted
    pkt_miss, miq = gi.deduce_prime_config(
        domain_id="Resistor_Equilibrium",
        target_sig=good_sig,
        requested_operators=("How",),
        required_predicates=("kirchhoff_current_law", "unverified_quantum_flux_datum"),
    )
    assert miq is not None
    assert miq.requester == BusEndpoint.OPENGI
    assert "unverified_quantum_flux_datum" in miq.missing_predicates
    assert pkt_miss.transport_status != TransportStatus.EXACT_TRANSPORT

    # 3. Scalar collision & malformed signature rejection
    trap_sig = DomainTypeSignature(
        domain_id="Dissipative_Trap",
        prime_profile=(0.38, 0.30, 0.12, 0.10, 0.10),
        universe_level=0,
        conservation_class=ConservationClass.DISSIPATIVE_STOCHASTIC,
        constraints=frozenset({StructuralConstraint("kirchhoff_current_law", False)}),
    )
    tr_bad = gi.verify_and_transport("proof_Resistor_Equilibrium", trap_sig, max_epsilon=0.05)
    assert tr_bad.admissible is False
    assert tr_bad.status == TransportStatus.REJECTED_SCALAR_COLLISION

    # 4. Bounded SymPy verification (when installed in .venv)
    if HAS_SYMPY:
        ok, _ = gi.solver.verify_algebraic_identity("(x + y)**2", "x**2 + 2*x*y + y**2")
        assert ok is True
        nope, _ = gi.solver.verify_algebraic_identity("x + 1", "x + 2")
        assert nope is False


def test_opengi_stratified_dynamic_evolution_v0_to_v1_to_v2():
    gi = OpenGIEngine()
    dc = OpenDCGovernor(human_signoff_required=False)
    bus = InProcessBus()
    dc.attach_to_bus(bus)
    gi.attach_to_bus(bus)

    # Reject non-stratified L4 branch or future epoch >= current_synthesis_epoch
    bad_l4 = L3SnapshotResponse(
        requested_up_to_epoch=0,
        current_synthesis_epoch=1,
        items=(
            L3SnapshotItem(
                mce_id="l4_draft_bad",
                layer=int(KnowledgeLayer.L4_USER_BRANCH),
                domain="Genomics_Frame",
                epoch_id=0,
                mass=3.0,
                complexity=2.0,
                prime_profile=(0.24, 0.34, 0.24, 0.10, 0.08),
                def_omega=0.02,
                caki=0.81,
                schema_hash="bad_l4",
            ),
        ),
    )
    with pytest.raises(BusStratificationError):
        gi.evolve_from_l3_snapshot(bad_l4)

    bad_epoch = L3SnapshotResponse(
        requested_up_to_epoch=1,
        current_synthesis_epoch=1,
        items=(
            L3SnapshotItem(
                mce_id="l3_same_epoch",
                layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
                domain="Genomics_Frame",
                epoch_id=1,
                mass=4.0,
                complexity=2.0,
                prime_profile=(0.24, 0.34, 0.24, 0.10, 0.08),
                def_omega=0.02,
                caki=0.81,
                schema_hash="bad_ep",
            ),
        ),
    )
    with pytest.raises(BusStratificationError):
        gi.evolve_from_l3_snapshot(bad_epoch)

    # Valid Epoch 0 -> v1 (read during synthesis epoch 1)
    snap_e0 = L3SnapshotResponse(
        requested_up_to_epoch=0,
        current_synthesis_epoch=1,
        items=(
            L3SnapshotItem(
                mce_id="l2_genomics_orf",
                layer=int(KnowledgeLayer.L2_SCIENTIFIC),
                domain="Genomics_Frame",
                epoch_id=0,
                mass=6.0,
                complexity=3.0,
                prime_profile=(0.30, 0.32, 0.20, 0.10, 0.08),
                def_omega=0.02,
                caki=0.83,
                schema_hash="snap0",
            ),
        ),
    )
    deltas1, reqs1, _ = gi.evolve_from_l3_snapshot(snap_e0, bus=bus)
    assert len(deltas1) == 1 and len(reqs1) == 0
    assert deltas1[0].from_version == "v0" and deltas1[0].to_version == "v1"
    assert deltas1[0].chi_contra == 0.0
    assert gi.archive.latest_version_id == "v1"

    # Valid Epoch 1 -> v2 (read during synthesis epoch 2)
    snap_e1 = L3SnapshotResponse(
        requested_up_to_epoch=1,
        current_synthesis_epoch=2,
        items=(
            L3SnapshotItem(
                mce_id="l3_macro_economy",
                layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
                domain="Economy_CoEx",
                epoch_id=1,
                mass=8.0,
                complexity=4.0,
                prime_profile=(0.24, 0.34, 0.22, 0.10, 0.10),
                def_omega=0.015,
                caki=0.84,
                schema_hash="snap1",
            ),
        ),
    )
    deltas2, reqs2, _ = gi.evolve_from_l3_snapshot(snap_e1, bus=bus)
    assert len(deltas2) == 1 and len(reqs2) == 0
    assert deltas2[0].from_version == "v1" and deltas2[0].to_version == "v2"
    assert gi.archive.latest_version_id == "v2"
    assert gi.archive.get_version("v0").domain_id == "Eight_Pillar_Seed"
    assert len(dc.evolution_audit_log) == 2


def test_opengi_100pct_opendc_escalation_on_p19_conflict_and_tier3_touch():
    p19_snap = L3SnapshotResponse(
        requested_up_to_epoch=0,
        current_synthesis_epoch=1,
        items=(
            L3SnapshotItem(
                mce_id="l3_p19_conflict",
                layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
                domain="Conflict_Domain",
                epoch_id=0,
                mass=5.0,
                complexity=3.0,
                prime_profile=(0.22, 0.34, 0.22, 0.12, 0.10),
                def_omega=0.22,  # Triggers P-19 high-defect conflict escalation (> 0.15)
                caki=0.79,
                schema_hash="p19_hash",
            ),
        ),
    )
    tier3_snap = L3SnapshotResponse(
        requested_up_to_epoch=1,
        current_synthesis_epoch=2,
        items=(
            L3SnapshotItem(
                mce_id="l3_tier3_sovereign",
                layer=int(KnowledgeLayer.L3_CROSS_DOMAIN),
                domain="Clinical_Authorization",
                epoch_id=1,
                mass=7.0,
                complexity=4.0,
                prime_profile=(0.20, 0.32, 0.20, 0.14, 0.14),
                def_omega=0.03,
                caki=0.84,
                schema_hash="t3_hash",
            ),
        ),
    )
    t3_cons = {"Clinical_Authorization": ConservationClass.NORMATIVE_SOVEREIGN}
    t3_preds = {"Clinical_Authorization": frozenset({StructuralConstraint("human_sovereignty_gate", True)})}

    # Case A: Strict human_signoff_required=True + Fail-Closed Provider (approve_all=False)
    # 100% escalated to OpenDC and blocked from advancing OpenGI archive
    gi_strict = OpenGIEngine()
    dc_denied = OpenDCGovernor(
        human_signoff_required=True,
        signoff_provider=ExplicitTestSignOffProvider(approve_all=False),
    )
    bus_denied = InProcessBus()
    dc_denied.attach_to_bus(bus_denied)

    d1, r1, c1 = gi_strict.evolve_from_l3_snapshot(p19_snap, bus=bus_denied)
    d2, r2, c2 = gi_strict.evolve_from_l3_snapshot(
        tier3_snap, bus=bus_denied, domain_constraints=t3_preds, domain_conservation=t3_cons
    )
    assert len(r1) == 1 and d1[0].p19_conflict_detected is True and c1[0].approved is False
    assert len(r2) == 1 and d2[0].touches_tier3_boundary is True and c2[0].approved is False
    assert gi_strict.archive.latest_version_id == "v0"

    # Case B: Strict human_signoff_required=True + Explicit Human Approval -> admits v1, v2
    gi_ok = OpenGIEngine()
    dc_ok = OpenDCGovernor(
        human_signoff_required=True,
        signoff_provider=ExplicitTestSignOffProvider(approve_all=True, approver_identity="dr_auditor"),
    )
    bus_ok = InProcessBus()
    dc_ok.attach_to_bus(bus_ok)

    _, reqs_a, certs_a = gi_ok.evolve_from_l3_snapshot(p19_snap, bus=bus_ok)
    _, reqs_b, certs_b = gi_ok.evolve_from_l3_snapshot(
        tier3_snap, bus=bus_ok, domain_constraints=t3_preds, domain_conservation=t3_cons
    )
    assert len(reqs_a) == 1 and certs_a[0].approved is True and certs_a[0].is_phenomenal_human_authority is True
    assert len(reqs_b) == 1 and certs_b[0].approved is True and certs_b[0].signoff_bypassed_prototype_mode is False
    assert gi_ok.archive.latest_version_id == "v2"

    # Case C: Prototype default human_signoff_required=False -> bypasses cleanly with explicit audit flag
    gi_proto = OpenGIEngine()
    dc_proto = OpenDCGovernor(human_signoff_required=False)
    bus_proto = InProcessBus()
    dc_proto.attach_to_bus(bus_proto)
    _, reqs_p1, certs_p1 = gi_proto.evolve_from_l3_snapshot(p19_snap, bus=bus_proto)
    _, reqs_p2, certs_p2 = gi_proto.evolve_from_l3_snapshot(
        tier3_snap, bus=bus_proto, domain_constraints=t3_preds, domain_conservation=t3_cons
    )
    assert len(reqs_p1) == 1 and certs_p1[0].approved is True and certs_p1[0].signoff_bypassed_prototype_mode is True
    assert len(reqs_p2) == 1 and certs_p2[0].approved is True and certs_p2[0].signoff_bypassed_prototype_mode is True
    assert gi_proto.archive.latest_version_id == "v2"


def test_phase2_package_import_dag_hygiene():
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"

    for py_file in (src_root / "opengi").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("opendc", "opendi", "openci", "torch", "transformers"))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("opendc", "opendi", "openci", "torch", "transformers"))

    for py_file in (src_root / "opendc").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("opengi", "opendi", "openci"))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("opengi", "opendi", "openci"))
