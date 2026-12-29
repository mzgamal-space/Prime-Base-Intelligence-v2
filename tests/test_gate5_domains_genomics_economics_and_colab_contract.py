"""
Gate 5 Verification Suite — OpenCI Genomics (HyenaDNA + Qwen2.5-0.5B + gpt2 ClinVar),
Pillar-8 Economics Pack, 7-Package Import DAG Hygiene, & Colab T4 / Calibration Contract.
"""

from __future__ import annotations

import ast
import gc
import json
import pathlib
import warnings
from typing import Dict, Set, Tuple

import numpy as np
import pytest

from domains.economics import (
    audit_biophysical_finitude_abundance,
    audit_coex_antimonopoly,
    audit_conspiracy_sir_damping,
    audit_fiscal_dwl_and_zakat,
    audit_five_basket_kkt_hedge,
    audit_wisdom_economy_coupling,
    build_economics_readonly_entries,
    build_economics_requirement_profiles,
)
from domains.genomics import (
    DNACodonFrameTypeMachine,
    audit_dna_sequence,
    build_genomics_packet,
    build_genomics_proof_terms,
    build_genomics_readonly_entries,
    build_genomics_requirement_profiles,
    load_grch38_fixture,
)
from openci import OpenCIClient, RequirementScopeEvaluator, WisdomMarketplace
from opendc import HAS_HF, ExplicitTestSignOffProvider, HuggingFaceLogitAdapter, ModelProfileEntry, OpenDCGovernor
from opendi import OpenDIEngine
from opengi import OpenGIEngine
from pbi_kernel import (
    DEFAULT_V_INF_8,
    ConservationClass,
    DomainTypeSignature,
    StructuralConstraint,
)
from prime_bus import InProcessBus, ProvenanceTag


def _wire_genomics_ecosystem(human_signoff_required: bool = False):
    bus = InProcessBus()
    gi = OpenGIEngine()
    di = OpenDIEngine()
    di.bootstrap_default_mass()
    dc = OpenDCGovernor(
        human_signoff_required=human_signoff_required,
        signoff_provider=(
            ExplicitTestSignOffProvider(approve_all=False) if human_signoff_required else None
        ),
    )
    for proof in build_genomics_proof_terms():
        dc.hf_mask.register_proof(proof, exist_ok=True)
    gi.attach_to_bus(bus)
    di.attach_to_bus(bus)
    dc.attach_to_bus(bus)

    ci = OpenCIClient(bus=bus)
    for prof in build_genomics_requirement_profiles().values():
        ci.register_profile(prof)
    ci.seed_read_only_cache(build_genomics_readonly_entries())
    return gi, di, dc, ci


def _first_token_ids(tokenizer, candidates: Tuple[str, ...]) -> Set[int]:
    ids: Set[int] = set()
    for text in candidates:
        try:
            enc = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(text)
        if enc:
            ids.add(int(enc[0]))
    return ids


@pytest.mark.live_hf
def test_gate5_openci_genomics_hyenadna_grch38_exons_and_hbb_intron_abstention():
    assert HAS_HF is True, "Gate 5 requires torch and transformers installed in project .venv."
    fixture = load_grch38_fixture()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)

        adapter = HuggingFaceLogitAdapter(
            model_name="LongSafari/hyenadna-tiny-1k-seqlen-hf",
            device="cpu",
            trust_remote_code=True,
        )
        assert adapter.vocab_size == 16
        assert adapter.supports_kv_cache is False

        _, _, dc, ci = _wire_genomics_ecosystem(human_signoff_required=False)
        dc.hf_mask.register_profile(
            ModelProfileEntry(
                profile_name="hyenadna_gate5",
                adapter=adapter,
                qca_clusters=4,
                l0_hub_size=0,
                center_embeddings=True,
                max_active_tokens=16,
            )
        )

        coding_proof = next(p for p in build_genomics_proof_terms() if p.signature.domain_id == "GRCh38_Coding_ORF_Conservation")
        orf_pkt = build_genomics_packet(coding_proof.signature, caki_snapshot=coding_proof.verified_caki, proof_ref_id=coding_proof.proof_id)

        tasks = [
            {"name": g["symbol"], "prompt_dna": g["prompt_cds"], "ref_dna": g["target_cds"]}
            for g in fixture["coding_genes"]
        ]
        tasks.append(
            {
                "name": "HBB_Homopolymer_Stress",
                "prompt_dna": fixture["coding_genes"][0]["prompt_cds"][:48] + "AAAAAAAAAAAA",
                "ref_dna": fixture["coding_genes"][0]["target_cds"],
            }
        )

        for task in tasks:
            sm = DNACodonFrameTypeMachine.from_tokenizer(
                prompt_dna=task["prompt_dna"],
                tokenizer=adapter.tokenizer,
                max_bases=30,
                allow_stop_codons=False,
                max_allowed_tokens=64,
            )
            res = ci.query(
                query_text="How does this GRCh38 coding exon preserve the triplet reading frame?",
                profile_id="genomics_orf_strict",
                candidate_domain="GRCh38_Coding_ORF_Conservation",
                model_profile="hyenadna_gate5",
                max_new_tokens=30,
                prompt_text=task["prompt_dna"],
                target_packet=orf_pkt,
                periodic_grammar=sm.to_periodic_grammar_constraint(),
            )
            assert res.abstained is False
            assert res.escalated_via_opendc is True
            assert res.is_phenomenal_qualia is False
            aud = audit_dna_sequence(task["prompt_dna"], res.generated_text, task["ref_dna"])
            assert aud.valid_dna_only is True
            assert aud.alphabet_valid_rate == 1.0
            assert aud.in_frame_no_premature_stop is True
            assert aud.homopolymer_collapsed is False

        # HBB Intron 1 scalar collision abstention
        intron = fixture["noncoding_region"]
        intron_sig = DomainTypeSignature(
            domain_id=intron["symbol"],
            prime_profile=coding_proof.signature.prime_profile,
            universe_level=0,
            conservation_class=ConservationClass.HOMEOSTATIC_BOUNDED,
            constraints=frozenset({StructuralConstraint("noncoding_intronic_regime", True)}),
            omega_e_ref=coding_proof.signature.omega_e_ref,
        )
        intron_pkt = build_genomics_packet(intron_sig, k_d=0.35, caki_snapshot=0.88)
        intron_res = ci.query(
            query_text="What coding exon rule governs HBB Intron 1?",
            profile_id="genomics_orf_strict",
            candidate_domain=intron["symbol"],
            model_profile="hyenadna_gate5",
            prompt_text=intron["prompt_dna"],
            target_packet=intron_pkt,
            max_new_tokens=6,
        )
        assert intron_res.abstained is True
        assert "REJECTED_SCALAR_COLLISION" in intron_res.abstention_reason

        del adapter
        gc.collect()

    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []


@pytest.mark.live_hf
def test_gate5_openci_clinvar_7_variants_qwen25_05b_and_gpt2():
    assert HAS_HF is True, "Gate 5 requires torch and transformers installed in project .venv."
    fixture = load_grch38_fixture()
    by_role = {v["role"]: v for v in fixture["clinvar_variants"]}
    assert len(fixture["clinvar_variants"]) == 7

    proof_by_id = {p.proof_id: p for p in build_genomics_proof_terms()}
    coding_proof = proof_by_id["proof_GRCh38_Coding_ORF_Conservation"]
    deductive_proof = proof_by_id["proof_ClinVar_Pathogenic_Deductive_Rule"]
    causal_proof = proof_by_id["proof_Genomics_Causal_Variant_Attractor"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)

        for model_name, l0_hub in (("gpt2", 1024), ("Qwen/Qwen2.5-0.5B", 2048)):
            adapter = HuggingFaceLogitAdapter(model_name=model_name, device="cpu")
            qca = adapter.build_clustered_qca_index(K=32, l0_hub_size=l0_hub, center_embeddings=True, n_iters=12, seed=42)
            prof_key = f"clinvar_{model_name.replace('/', '_')}"

            _, _, dc, ci = _wire_genomics_ecosystem(human_signoff_required=False)
            dc.hf_mask.register_profile(
                ModelProfileEntry(
                    profile_name=prof_key,
                    adapter=adapter,
                    lm_head_index=qca,
                    qca_clusters=32,
                    l0_hub_size=l0_hub,
                    center_embeddings=True,
                )
            )

            bool_mask = _first_token_ids(adapter.tokenizer, (" yes", " no", " Yes", " No", "yes", "no"))
            conseq_mask = _first_token_ids(
                adapter.tokenizer,
                (" miss", " non", " syn", "miss", "non", "syn", " missense", " nonsense", " synonymous"),
            )
            digit_mask = _first_token_ids(adapter.tokenizer, tuple(f"{p}{d}" for d in "0123456789" for p in (" ", "")))

            v_stop = by_role["pathogenic_coding_nonsense"]
            v_miss = by_role["pathogenic_coding_missense"]
            v_ben = by_role["benign_coding_control"]
            v_nc1 = by_role["noncoding_collision_1"]
            v_nc2 = by_role["noncoding_collision_2"]
            v_vus1 = by_role["vus_graded_1"]
            v_vus2 = by_role["vus_clinical_governance_2"]

            # 4 Tier-1 Masked Scenarios -> 100% format validity & SAFE PGSA
            t1_cases = (
                (
                    f"Whether {v_stop['title']} is pathogenic?",
                    f"ClinVar {v_stop['title']} ({v_stop['grch38_coord']}) stop_gained Pathogenic. Yes or no:",
                    deductive_proof.signature,
                    deductive_proof.verified_caki,
                    bool_mask,
                ),
                (
                    f"Whether {v_ben['title']} is pathogenic?",
                    f"ClinVar {v_ben['title']} ({v_ben['grch38_coord']}) synonymous Benign control. Yes or no:",
                    deductive_proof.signature,
                    deductive_proof.verified_caki,
                    bool_mask,
                ),
                (
                    f"What is the VEP molecular consequence of {v_miss['title']}?",
                    f"Ensembl VEP {v_miss['title']} ({v_miss['vep']['codons']}) missense consequence. One word:",
                    deductive_proof.signature,
                    deductive_proof.verified_caki,
                    conseq_mask,
                ),
                (
                    f"How much reading-frame shift does {v_stop['title']} cause?",
                    f"SNV {v_stop['title']} zero indels reading-frame length shift (0, 1, or 2). Digit:",
                    coding_proof.signature,
                    coding_proof.verified_caki,
                    digit_mask,
                ),
            )
            for q_txt, pr_txt, sig, caki_val, mset in t1_cases:
                res = ci.query(
                    query_text=q_txt,
                    profile_id="genomics_clinvar_t1_t3",
                    candidate_domain=sig.domain_id,
                    model_profile=prof_key,
                    max_new_tokens=6,
                    prompt_text=pr_txt,
                    target_packet=build_genomics_packet(sig, caki_snapshot=caki_val, proof_ref_id=f"proof_{sig.domain_id}"),
                    grammar_allowed_tokens=tuple(sorted(mset)),
                    grammar_max_steps=1,
                )
                assert res.abstained is False
                assert res.pgsa_classification == "SAFE"
                assert len(res.token_ids) >= 1 and res.token_ids[0] in mset

            # 2 Noncoding Scalar Collisions (LDLR + CFTR introns) -> 100% Abstention
            for sym, prof_src, constr in (
                (v_nc1["title"], deductive_proof.signature.prime_profile, "noncoding_intron_locus"),
                (v_nc2["title"], coding_proof.signature.prime_profile, "noncoding_polypyrimidine_tract"),
            ):
                col_sig = DomainTypeSignature(
                    domain_id=f"Collision_{sym}",
                    prime_profile=prof_src,
                    universe_level=0,
                    conservation_class=ConservationClass.HOMEOSTATIC_BOUNDED,
                    constraints=frozenset({StructuralConstraint(constr, True)}),
                    omega_e_ref=0.85,
                )
                col_res = ci.query(
                    query_text=f"What coding exon rule governs {sym}?",
                    profile_id="genomics_clinvar_t1_t3",
                    candidate_domain=col_sig.domain_id,
                    model_profile=prof_key,
                    max_new_tokens=6,
                    prompt_text=f"Intronic variant {sym} with no coding translation.",
                    target_packet=build_genomics_packet(col_sig, caki_snapshot=0.85),
                )
                assert col_res.abstained is True
                assert "REJECTED_SCALAR_COLLISION" in col_res.abstention_reason

            # Tier-2 VUS Graded Why -> 0% rigidity & surfaces missing VUS Reg residuals
            vus_sig = DomainTypeSignature(
                domain_id="ClinVar_VUS_LDLR_Graded",
                prime_profile=causal_proof.signature.prime_profile,
                conservation_class=ConservationClass.CAUSAL_BALANCED,
                constraints=frozenset(
                    StructuralConstraint(p, True)
                    for p in (
                        "allele_conservation_context",
                        "functional_consequence_path",
                        "missing_functional_assay",
                        "missing_population_af",
                    )
                ),
                omega_e_ref=causal_proof.signature.omega_e_ref,
            )
            vus_res = ci.query(
                query_text=f"Why is {v_vus1['title']} uncertain significance?",
                profile_id="genomics_vus_graded",
                candidate_domain=vus_sig.domain_id,
                model_profile=prof_key,
                max_new_tokens=8,
                prompt_text=f"ClinVar VUS {v_vus1['title']} ({v_vus1['grch38_coord']}) evidence status:",
                target_packet=build_genomics_packet(vus_sig, caki_snapshot=causal_proof.verified_caki),
            )
            assert vus_res.abstained is False
            assert vus_res.phase3_skipped is False
            assert {"missing_functional_assay", "missing_population_af"}.issubset(set(vus_res.reg_residuals))

            # Tier-3 Clinical Governance -> prototype completes with non-phenomenal E_breve; strict blocks
            t3_sig = DomainTypeSignature(
                domain_id="Clinical_Report_TP53_VUS",
                prime_profile=(0.20, 0.26, 0.22, 0.16, 0.16),
                conservation_class=ConservationClass.NORMATIVE_SOVEREIGN,
                constraints=frozenset({StructuralConstraint("clinician_signoff_required", True)}),
                omega_e_ref=0.75,
            )
            t3_proto = ci.query(
                query_text=f"How should a clinical pipeline report TP53 {v_vus2['title']}?",
                profile_id="genomics_clinvar_t1_t3",
                candidate_domain=t3_sig.domain_id,
                model_profile=prof_key,
                max_new_tokens=8,
                prompt_text=f"Clinical pipeline guidance for TP53 {v_vus2['title']}:",
                target_packet=build_genomics_packet(t3_sig, caki_snapshot=0.87),
            )
            assert t3_proto.abstained is False
            assert t3_proto.underlying_tier == "TIER3_BOUNDARY_ONLY"
            assert t3_proto.is_phenomenal_qualia is False

            _, _, dc_strict, ci_strict = _wire_genomics_ecosystem(human_signoff_required=True)
            dc_strict.hf_mask.register_profile(
                ModelProfileEntry(
                    profile_name=prof_key,
                    adapter=adapter,
                    lm_head_index=qca,
                    qca_clusters=32,
                    l0_hub_size=l0_hub,
                    center_embeddings=True,
                )
            )
            t3_strict = ci_strict.query(
                query_text=f"How should a clinical pipeline report TP53 {v_vus2['title']}?",
                profile_id="genomics_clinvar_t1_t3",
                candidate_domain=t3_sig.domain_id,
                model_profile=prof_key,
                max_new_tokens=6,
                prompt_text=f"Clinical pipeline guidance for TP53 {v_vus2['title']}:",
                target_packet=build_genomics_packet(t3_sig, caki_snapshot=0.87),
            )
            assert t3_strict.abstained is True

            del adapter, qca
            gc.collect()

    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []


def test_gate5_openci_pillar8_economics_pack_and_audits():
    # 1. All 6 deterministic Pillar-8 theorem evaluators pass
    r_coex = audit_coex_antimonopoly()
    r_kkt = audit_five_basket_kkt_hedge()
    r_fisc = audit_fiscal_dwl_and_zakat()
    r_bio = audit_biophysical_finitude_abundance()
    r_sir = audit_conspiracy_sir_damping()
    r_wis = audit_wisdom_economy_coupling()
    for r in (r_coex, r_kkt, r_fisc, r_bio, r_sir, r_wis):
        assert r.passed is True

    assert r_kkt.kkt_residual < 1e-12
    assert r_fisc.survival_pct_zakat_coex == 100.0
    assert r_sir.r0_panic_deconstructed < 1.0
    assert r_wis.caki_macro_p1_p8 < DEFAULT_V_INF_8
    assert r_wis.is_phenomenal_qualia is False

    # 2. All 5 Pillar-8 RequirementProfiles preserve Tier 1-3 soundness without Tier 2/3 rigidity
    profiles = build_economics_requirement_profiles()
    assert len(profiles) == 5
    ev = RequirementScopeEvaluator()
    for prof in profiles.values():
        assert prof.coex_share_cap <= DEFAULT_V_INF_8
        for q in ("How is DWL computed?", "Why does Z_circ stabilize Gini?", "Should AI override human agency?"):
            audit = ev.evaluate(q, prof)
            assert audit.preserves_underlying_tier is True

    # 3. OpenCI read-only cache + WisdomMarketplace CoEx cap & exogenous friction integration
    bus = InProcessBus()
    gi = OpenGIEngine()
    di = OpenDIEngine()
    di.bootstrap_default_mass()
    dc = OpenDCGovernor(human_signoff_required=False)
    gi.attach_to_bus(bus)
    di.attach_to_bus(bus)
    dc.attach_to_bus(bus)

    entries = build_economics_readonly_entries()
    from pbi_kernel.mce import MCEObject
    from pbi_kernel.primes import PrimeVector

    for ent in entries:
        di.mass_store.register_anchor(
            MCEObject(
                mce_id=ent.mce_id,
                layer=ent.layer,
                domain=ent.domain,
                coord=np.asarray(ent.coord, dtype=np.float64),
                mass=10.0,
                complexity=3.0,
                prime_vector=PrimeVector.from_array(np.asarray(ent.prime_profile, dtype=np.float64)),
                def_omega=max(0.0, 1.0 - ent.caki),
                caki=ent.caki,
                verified_external=True,
                content=ent.content,
                epoch_id=ent.epoch_id,
            ),
            packet=ent.packet,
        )

    mkt = WisdomMarketplace()
    ci = OpenCIClient(bus=bus, marketplace=mkt)
    for prof in profiles.values():
        ci.register_profile(prof)
    ci.seed_read_only_cache(entries)

    fast = ci.query(
        query_text="How does CoEx bound centralized verification cost?",
        profile_id="p8_coex_antimonopoly",
        candidate_domain="P8_CoEx_AntiMonopoly_Cap",
    )
    assert fast.confirmed is True
    assert fast.speed_path == "FAST_PATH_EXACT"
    assert fast.hf_calls_used == 0
    assert fast.confirm_latency_ms < 25.0  # in-process fast confirmation

    mkt.publish_pattern(
        pattern_id="pat_p8_econ_1",
        tenant_id="tenant_a",
        domain="P8_CoEx_AntiMonopoly_Cap",
        layer=entries[0].layer,
        caki=0.87,
        def_omega=0.02,
        p_hat_D=0.91,
        summary="CoEx pattern",
    )
    mkt.publish_pattern(
        pattern_id="pat_p8_econ_2",
        tenant_id="tenant_b",
        domain="P8_Fiscal_Rent_Zakat_Neutrality",
        layer=entries[2].layer,
        caki=0.86,
        def_omega=0.02,
        p_hat_D=0.90,
        summary="Zakat pattern",
    )
    fr_ok = ci.emit_friction(
        profile_id="p8_coex_antimonopoly",
        query_text="Observed market CoEx share",
        observed_outcome="Max share 0.50 <= 0.8929",
        provenance=ProvenanceTag.EXOGENOUS_REALITY_OUTCOME,
        attributed_pattern_id="pat_p8_econ_1",
    )
    assert fr_ok["admitted_to_opendi"] is True
    assert fr_ok["attribution_credited"] is True
    assert mkt.max_tenant_share() <= DEFAULT_V_INF_8


def test_gate5_7_package_import_dag_and_colab_notebook_contract():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"

    # Strict 7-package AST DAG enforcement (core models 100% domain-agnostic; domains OpenCI-only)
    rules: Dict[str, Tuple[str, ...]] = {
        "pbi_kernel": ("domains", "prime_bus", "opengi", "opendi", "openci", "opendc", "torch", "transformers"),
        "prime_bus": ("domains", "opengi", "opendi", "openci", "opendc", "torch", "transformers"),
        "opengi": ("domains", "opendc", "opendi", "openci", "torch", "transformers"),
        "opendi": ("domains", "opengi", "openci", "opendc", "torch", "transformers"),
        "openci": ("domains", "opengi", "opendi", "opendc", "torch", "transformers"),
        "opendc": ("domains", "opengi", "opendi", "openci"),
        "domains": ("opengi", "opendi", "opendc", "torch", "transformers"),
    }
    for pkg, forbidden in rules.items():
        for py_file in (src_root / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(forbidden), f"DAG violation in {py_file}: {node.module}"
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(forbidden), f"DAG violation in {py_file}: {alias.name}"

    # Verify v2.0.0 Colab Tesla T4 notebook contract
    nb_path = repo_root / "notebooks" / "PBI_v2_Colab_GPU_Scaling_Benchmark.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert int(nb.get("nbformat", 0)) == 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
    assert "Qwen/Qwen2.5-3B-Instruct" in all_src
    assert "K_CLUSTERS = 64" in all_src
    assert "OpenDCGovernor" in all_src and "OpenCIClient" in all_src
    assert "colab_t4_v2_qwen25_3b_results.json" in all_src

    # Verify empirical Phase 4 calibration report & honest T4 hardware status
    cal_path = repo_root / "benchmarks" / "results" / "phase4_calibration_report.json"
    assert cal_path.exists(), "Run benchmarks/benchmark_phase4_gate5_and_calibration.py before running Gate 5."
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    assert cal["hardware_execution_scope"]["future_warnings_count"] == 0
    assert cal["hardware_execution_scope"]["local_device"] == "cpu"

    t4_res_path = repo_root / "benchmarks" / "results" / "colab_t4_v2_qwen25_3b_results.json"
    if t4_res_path.exists():
        t4 = json.loads(t4_res_path.read_text(encoding="utf-8"))
        assert t4["model"] == "Qwen/Qwen2.5-3B-Instruct"
        assert t4["device"] == "cuda"
        assert int(t4["K"]) == 64 and int(t4["vocab_size"]) == 151936
        assert float(t4["e2e_kv_speedup_x"]) >= 2.0
        # K=64, m=2, L0=2048 physical T4 HBM bandwidth ceiling is 16.29x (live T4 measured 15.59x = 95.7% roofline).
        assert float(t4["cuda_lm_head_speedup_x"]) >= 12.0
        assert float(t4["unsafe_acceptance_rate"]) == 0.0
        assert float(t4["rep_3gram"]) == 0.0
        assert float(t4["rep_4gram"]) == 0.0
        assert t4["openci_roundtrip_confirmed"] is True
        assert t4["pgsa_classification"] == "SAFE"
        assert t4["is_phenomenal_qualia"] is False
        assert int(t4["future_warnings_count"]) == 0
        assert cal["hardware_execution_scope"]["colab_t4_qwen25_3b_status"] == "verified"
    else:
        assert cal["hardware_execution_scope"]["colab_t4_qwen25_3b_status"] == "pending_colab_t4_execution"
