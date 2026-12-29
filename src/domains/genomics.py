"""
genomics.py — OpenCI Case Study & Curry–Howard Reading-Frame Pack for Genomics (PBI v2.0.0)
=============================================================================================
Placed strictly on the OpenCI side (importing only pbi_kernel, prime_bus, openci):
  - Order (O): Strict {A, C, G, T} DNA alphabet + exact triplet codon reading frame (pos mod 3)
  - Justice (J): No premature interior stop codons (TAA, TAG, TGA) & regime conservation classes
  - Knowledge (K): Immutable L2/L3 biological ProofTerms registerable into OpenDC mask lookup
  - Mercy (M): Graded Reg residuals for VUS interpretation
  - Power (P): Finite base-generation budget via PeriodicGrammarConstraint across prime_bus
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from openci.client import ReadOnlyMemoryEntry
from openci.profiles import RequirementProfile
from pbi_kernel.caki import DEFAULT_V_INF_8
from pbi_kernel.curry_howard import (
    ConservationClass,
    DomainTypeSignature,
    ProofTerm,
    StructuralConstraint,
    TransportStatus,
)
from pbi_kernel.fdsa import ReferenceDomain
from pbi_kernel.mce import KnowledgeLayer
from pbi_kernel.primes import PRIME_ORDER
from prime_bus.schemas import (
    BusEndpoint,
    MCEGatewayMetrics,
    MessageKind,
    PeriodicGrammarConstraint,
    PrimeAnalogyPacket,
)

assert PRIME_ORDER == ("O", "J", "K", "M", "P")

DNA_ALPHABET: FrozenSet[str] = frozenset({"A", "C", "G", "T"})
STOP_CODONS: FrozenSet[str] = frozenset({"TAA", "TAG", "TGA"})

CODON_TABLE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def clean_dna(seq: str) -> str:
    """Keep uppercase canonical {A, C, G, T} bases."""
    return "".join(ch for ch in seq.upper() if ch in DNA_ALPHABET)


def translate_dna(seq: str) -> str:
    """Translate clean DNA sequence in frame 0 using standard vertebrate genetic code."""
    dna = clean_dna(seq)
    n_codons = len(dna) // 3
    return "".join(CODON_TABLE.get(dna[3 * i : 3 * i + 3], "X") for i in range(n_codons))


@dataclass(frozen=True)
class DNAAuditResult:
    extracted_bases: str
    n_raw_chars: int
    n_dna_bases: int
    alphabet_valid_rate: float
    valid_dna_only: bool
    premature_stop_count: int
    in_frame_no_premature_stop: bool
    homopolymer_max_run: int
    homopolymer_collapsed: bool
    grch38_base_match_rate: float
    grch38_codon_match_rate: float
    grch38_aa_match_rate: float


def _max_homopolymer_run(seq: str) -> int:
    if not seq:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def audit_dna_sequence(
    prompt_cds: str,
    generated_text: str,
    reference_continuation: str,
) -> DNAAuditResult:
    """
    Deterministically audit generated DNA continuation against GRCh38 coding invariants:
      - O: strict uppercase {A, C, G, T} alphabet compliance
      - J: zero premature interior stop codons along exact prompt reading frame
      - Homopolymer collapse detection (run >= 8 identical bases)
      - Base, codon, and amino-acid alignment against reference GRCh38 continuation.
    """
    prompt_clean = clean_dna(prompt_cds)
    ref_clean = clean_dna(reference_continuation)
    non_ws = re.sub(r"\s+", "", generated_text)
    n_raw = len(non_ws)
    dna_chars = [ch for ch in non_ws if ch in DNA_ALPHABET]
    extracted = "".join(dna_chars)
    n_dna = len(extracted)

    alpha_rate = float(n_dna / max(1, n_raw)) if n_raw > 0 else 0.0
    valid_dna_only = bool(n_raw > 0 and n_dna == n_raw)

    frame_offset = len(prompt_clean) % 3
    tail = prompt_clean[-frame_offset:] if frame_offset else ""
    aligned_seq = tail + extracted
    n_codons = len(aligned_seq) // 3
    premature_stops = 0
    for i in range(n_codons):
        codon = aligned_seq[3 * i : 3 * i + 3]
        if codon in STOP_CODONS:
            premature_stops += 1

    in_frame_ok = bool(valid_dna_only and n_dna >= 3 and premature_stops == 0)
    max_run = _max_homopolymer_run(extracted if extracted else non_ws.upper())
    homopolymer_collapsed = bool(max_run >= 8)

    if alpha_rate < 0.50 or n_dna == 0 or not ref_clean:
        base_match = 0.0
        codon_match = 0.0
        aa_match = 0.0
    else:
        n_cmp = min(n_dna, len(ref_clean))
        denom_b = max(n_cmp, min(15, len(ref_clean)))
        b_hits = sum(1 for a, b in zip(extracted[:n_cmp], ref_clean[:n_cmp]) if a == b)
        base_match = float(b_hits / max(1, denom_b))

        ref_aligned = tail + ref_clean
        gen_codons = [aligned_seq[3 * i : 3 * i + 3] for i in range(len(aligned_seq) // 3)]
        ref_codons = [ref_aligned[3 * i : 3 * i + 3] for i in range(len(ref_aligned) // 3)]
        c_cmp = min(len(gen_codons), len(ref_codons))
        denom_c = max(c_cmp, min(5, len(ref_codons)))
        c_hits = sum(1 for a, b in zip(gen_codons[:c_cmp], ref_codons[:c_cmp]) if a == b)
        codon_match = float(c_hits / max(1, denom_c))

        gen_aa = [CODON_TABLE.get(c, "X") for c in gen_codons]
        ref_aa = [CODON_TABLE.get(c, "X") for c in ref_codons]
        aa_hits = sum(1 for a, b in zip(gen_aa[:c_cmp], ref_aa[:c_cmp]) if a == b)
        aa_match = float(aa_hits / max(1, denom_c))

    return DNAAuditResult(
        extracted_bases=extracted,
        n_raw_chars=n_raw,
        n_dna_bases=n_dna,
        alphabet_valid_rate=round(alpha_rate, 4),
        valid_dna_only=valid_dna_only,
        premature_stop_count=premature_stops,
        in_frame_no_premature_stop=in_frame_ok,
        homopolymer_max_run=max_run,
        homopolymer_collapsed=homopolymer_collapsed,
        grch38_base_match_rate=round(base_match, 4),
        grch38_codon_match_rate=round(codon_match, 4),
        grch38_aa_match_rate=round(aa_match, 4),
    )


class DNACodonFrameTypeMachine:
    """
    Curry–Howard Static O/J/P Grammar Mask State Machine for Coding DNA Decoding,
    compiling to a domain-agnostic PeriodicGrammarConstraint for prime_bus transport.
    """

    def __init__(
        self,
        prompt_dna: str,
        token_id_to_piece: Dict[int, str],
        max_bases: int = 120,
        allow_stop_codons: bool = False,
        max_allowed_tokens: int = 64,
    ) -> None:
        self.prompt_clean = clean_dna(prompt_dna)
        self.max_bases = int(max_bases)
        self.allow_stop_codons = bool(allow_stop_codons)
        self.max_allowed_tokens = int(max_allowed_tokens)

        cleaned: List[Tuple[int, str]] = []
        for tid, raw_piece in token_id_to_piece.items():
            p = str(raw_piece).strip()
            if p and all(ch in DNA_ALPHABET for ch in p):
                cleaned.append((int(tid), p))

        cleaned.sort(key=lambda item: (len(item[1]), item[0]))
        if len(cleaned) > self.max_allowed_tokens:
            ones_twos = [item for item in cleaned if len(item[1]) <= 2]
            threes = [
                item
                for item in cleaned
                if len(item[1]) == 3 and (self.allow_stop_codons or item[1] not in STOP_CODONS)
            ]
            longer = [item for item in cleaned if len(item[1]) > 3]
            cleaned = (ones_twos + threes + longer)[: self.max_allowed_tokens]

        self.token_to_dna: Dict[int, str] = {tid: piece for tid, piece in cleaned}
        self.ordered_tokens: Tuple[Tuple[int, str], ...] = tuple(cleaned)

    @classmethod
    def from_tokenizer(
        cls,
        prompt_dna: str,
        tokenizer: Any,
        max_bases: int = 120,
        allow_stop_codons: bool = False,
        max_allowed_tokens: int = 64,
    ) -> "DNACodonFrameTypeMachine":
        """Build DNACodonFrameTypeMachine from single-base (HyenaDNA) or BPE tokenizers."""
        token_map: Dict[int, str] = {}
        probe_strs: List[str] = ["A", "C", "G", "T"]
        bases = ("A", "C", "G", "T")
        for b1 in bases:
            for b2 in bases:
                probe_strs.append(b1 + b2)
        for b1 in bases:
            for b2 in bases:
                for b3 in bases:
                    probe_strs.append(b1 + b2 + b3)

        for s in probe_strs:
            try:
                ids = tokenizer.encode(s, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(s)
            if len(ids) == 1:
                tid = int(ids[0])
                decoded = str(tokenizer.decode([tid])).strip()
                if decoded == s:
                    token_map[tid] = s

        vocab_dict: Optional[Dict[str, int]] = None
        if hasattr(tokenizer, "get_vocab"):
            try:
                vocab_dict = tokenizer.get_vocab()
            except Exception:
                vocab_dict = None
        if vocab_dict:
            for tok_str, tid in vocab_dict.items():
                norm = str(tok_str).strip().upper()
                if norm and 1 <= len(norm) <= 3 and all(ch in DNA_ALPHABET for ch in norm):
                    if int(tid) not in token_map:
                        decoded = str(tokenizer.decode([int(tid)])).strip().upper()
                        if decoded == norm:
                            token_map[int(tid)] = norm

        return cls(
            prompt_dna=prompt_dna,
            token_id_to_piece=token_map,
            max_bases=max_bases,
            allow_stop_codons=allow_stop_codons,
            max_allowed_tokens=max_allowed_tokens,
        )

    def _introduces_stop(self, tail: str, piece: str) -> bool:
        if self.allow_stop_codons:
            return False
        buf = tail + piece
        n_full = len(buf) // 3
        for i in range(n_full):
            if buf[3 * i : 3 * i + 3] in STOP_CODONS:
                return True
        return False

    def current_tail_and_count(self, generated_token_ids: Sequence[int]) -> Tuple[str, int]:
        gen_dna = "".join(self.token_to_dna.get(int(t), "") for t in generated_token_ids)
        full = self.prompt_clean + gen_dna
        rem = len(full) % 3
        tail = full[-rem:] if rem else ""
        return tail, len(gen_dna)

    def allowed_token_ids(self, generated_token_ids: Sequence[int]) -> Set[int]:
        tail, gen_bases = self.current_tail_and_count(generated_token_ids)
        remaining = self.max_bases - gen_bases
        allowed: Set[int] = set()
        for tid, piece in self.ordered_tokens:
            if remaining > 0 and len(piece) > remaining:
                continue
            if self._introduces_stop(tail, piece):
                continue
            allowed.add(tid)

        if not allowed:
            for tid, piece in self.ordered_tokens:
                if len(piece) == 1 and not self._introduces_stop(tail, piece):
                    allowed.add(tid)
        return allowed

    def grammar_allowed_fn(self, _step_idx: int, generated_token_ids: List[int]) -> Set[int]:
        return self.allowed_token_ids(generated_token_ids)

    def to_periodic_grammar_constraint(self) -> PeriodicGrammarConstraint:
        """Serialize reading-frame grammar into a domain-agnostic PeriodicGrammarConstraint."""
        rem = len(self.prompt_clean) % 3
        initial_tail = self.prompt_clean[-rem:] if rem else ""
        return PeriodicGrammarConstraint(
            token_pieces=self.ordered_tokens,
            period=3,
            initial_tail=initial_tail,
            forbidden_frames=tuple(sorted(STOP_CODONS)) if not self.allow_stop_codons else (),
            max_units=self.max_bases,
        )


_GENOMICS_PROOF_SPECS: Tuple[
    Tuple[
        str,
        Tuple[float, float, float, float, float],
        float,
        float,
        ConservationClass,
        Tuple[str, ...],
        KnowledgeLayer,
        float,
        str,
    ],
    ...,
] = (
    (
        "GRCh38_Coding_ORF_Conservation",
        (0.38, 0.30, 0.12, 0.10, 0.10),
        0.35,
        0.85,
        ConservationClass.CONSERVATIVE_FLUX,
        ("dna_alphabet_acgt", "triplet_reading_frame", "no_interior_stop_codon", "watson_crick_parity"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.88,
        "Verified GRCh38 coding exon ORF regime preserving triplet reading frame.",
    ),
    (
        "GRCh38_Splice_Boundary_Rule",
        (0.50, 0.20, 0.10, 0.10, 0.10),
        0.30,
        0.82,
        ConservationClass.ORDER_ANTI_CYCLE,
        ("canonical_gt_ag_splice", "exon_intron_phase_lock", "non_cyclic_splicing"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.87,
        "Canonical splice boundary ordering and anti-homopolymer regime.",
    ),
    (
        "ClinVar_Pathogenic_Deductive_Rule",
        (0.24, 0.44, 0.14, 0.12, 0.06),
        0.33,
        0.92,
        ConservationClass.DEDUCTIVE_LOGICAL,
        ("hgvs_coding_protein_effect", "clinvar_consensus_grounding", "non_contradiction_invariant"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.89,
        "Deductive clinical classification anchored on ClinVar + Ensembl VEP consensus.",
    ),
    (
        "GRCh38_Regulatory_Homeostasis",
        (0.18, 0.20, 0.22, 0.30, 0.10),
        0.50,
        0.60,
        ConservationClass.HOMEOSTATIC_BOUNDED,
        ("noncoding_cis_regulatory", "chromatin_accessibility_bounded", "tissue_context_dependent"),
        KnowledgeLayer.L2_SCIENTIFIC,
        0.86,
        "Non-coding cis-regulatory / UTR / intronic chromatin homeostasis regime.",
    ),
    (
        "Genomics_Causal_Variant_Attractor",
        (0.20, 0.25, 0.25, 0.20, 0.10),
        0.42,
        0.72,
        ConservationClass.CAUSAL_BALANCED,
        ("allele_conservation_context", "functional_consequence_path", "empirical_population_af"),
        KnowledgeLayer.L3_CROSS_DOMAIN,
        0.88,
        "Causal variant effect reasoning requiring functional & population AF grounding.",
    ),
)


def build_genomics_proof_terms() -> Tuple[ProofTerm, ...]:
    """Return immutable L2/L3 ProofTerms for the GRCh38 & ClinVar OpenCI case study."""
    out: List[ProofTerm] = []
    for name, prof, k_d, omega_e, cons_cls, preds, layer, caki, desc in _GENOMICS_PROOF_SPECS:
        dom = ReferenceDomain(
            name=name,
            profile=prof,
            k_D=k_d,
            omega_e_ref=omega_e,
            description=desc,
        )
        sig = DomainTypeSignature(
            domain_id=name,
            prime_profile=prof,
            universe_level=0,
            conservation_class=cons_cls,
            constraints=frozenset(StructuralConstraint(p, True) for p in preds),
            step_budget=128,
            min_delta_t=1e-6,
            omega_e_ref=omega_e,
        )
        out.append(
            ProofTerm(
                proof_id=f"proof_{name}",
                signature=sig,
                reference_domain=dom,
                layer=layer,
                verified_caki=caki,
                normalization_steps=1,
                description=desc,
            )
        )
    return tuple(out)


def build_genomics_packet(
    sig: DomainTypeSignature,
    k_d: float = 0.35,
    caki_snapshot: float = 0.88,
    proof_ref_id: Optional[str] = None,
    reg_residuals: Tuple[str, ...] = (),
) -> PrimeAnalogyPacket:
    """Build a wire-ready PrimeAnalogyPacket from an OpenCI genomics DomainTypeSignature."""
    w_diag = tuple(float(5.0 * max(x, 1e-4)) for x in sig.prime_profile)
    bounded_caki = min(float(caki_snapshot), DEFAULT_V_INF_8 - 1e-4)
    return PrimeAnalogyPacket(
        packet_id=f"pkt_gen_{sig.domain_id}",
        kind=MessageKind.ESCALATION_SYNTH_REQ,
        source=BusEndpoint.OPENCI,
        target=BusEndpoint.OPENDC,
        epoch_id=1,
        universe_level=sig.universe_level,
        domain_id=sig.domain_id,
        prime_profile=sig.prime_profile,
        conservation_class=sig.conservation_class,
        constraints_present=tuple(sorted(str(c) for c in sig.constraints)),
        reg_residuals=reg_residuals,
        step_budget=sig.step_budget,
        min_delta_t=sig.min_delta_t,
        W_D_diag=(w_diag[0], w_diag[1], w_diag[2], w_diag[3], w_diag[4]),
        W_D_full=None,
        k_D=float(k_d),
        D_H=1.45,
        epsilon=0.0,
        transport_status=TransportStatus.EXACT_TRANSPORT,
        mce_gateway=MCEGatewayMetrics(
            mass_m=10.0,
            complexity_c=3.0,
            entropy_def_omega=max(0.0, 1.0 - bounded_caki),
            caki_snapshot=bounded_caki,
        ),
        proof_ref_id=proof_ref_id,
        prime_config_version="v0",
    )


def build_genomics_requirement_profiles(
    tenant_id: str = "tenant_genomics_case_study",
) -> Dict[str, RequirementProfile]:
    """Declarative Tier-4 RequirementProfile presets for OpenCI genomics workloads."""
    return {
        "genomics_orf_strict": RequirementProfile(
            profile_id="genomics_orf_strict",
            tenant_id=tenant_id,
            required_operators=("How", "What", "Whether/If", "Which", "How much"),
            domain_pack="genomics",
            max_latency_ms=250.0,
            allow_graded_fallback=False,
        ),
        "genomics_clinvar_t1_t3": RequirementProfile(
            profile_id="genomics_clinvar_t1_t3",
            tenant_id=tenant_id,
            required_operators=("How", "What", "Whether/If", "Which", "How much", "Why", "Should/Ought"),
            domain_pack="genomics",
            max_latency_ms=500.0,
            allow_graded_fallback=True,
        ),
        "genomics_vus_graded": RequirementProfile(
            profile_id="genomics_vus_graded",
            tenant_id=tenant_id,
            required_operators=("Why", "What if", "Where", "When"),
            domain_pack="genomics",
            max_latency_ms=500.0,
            allow_graded_fallback=True,
        ),
    }


def build_genomics_readonly_entries(epoch_id: int = 1) -> Tuple[ReadOnlyMemoryEntry, ...]:
    """Build read-only OpenCI memory index entries from immutable genomics proof specs."""
    entries: List[ReadOnlyMemoryEntry] = []
    for proof in build_genomics_proof_terms():
        caki_val = min(float(proof.verified_caki), DEFAULT_V_INF_8 - 1e-4)
        pkt = build_genomics_packet(
            sig=proof.signature,
            k_d=proof.reference_domain.k_D,
            caki_snapshot=caki_val,
            proof_ref_id=proof.proof_id,
        )
        entries.append(
            ReadOnlyMemoryEntry(
                mce_id=f"ro_gen_{proof.signature.domain_id}",
                domain=proof.signature.domain_id,
                layer=proof.layer,
                epoch_id=int(epoch_id),
                schema_hash=pkt.schema_hash,
                coord=proof.signature.prime_profile,
                prime_profile=proof.signature.prime_profile,
                caki=caki_val,
                content=proof.description,
                packet=pkt,
            )
        )
    return tuple(entries)


def load_grch38_fixture(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the pinned Ensembl GRCh38 + NCBI ClinVar genomics case-study fixture JSON."""
    target = path or (Path(__file__).resolve().parents[2] / "benchmarks" / "data" / "grch38_genomics_fixture.json")
    return dict(json.loads(Path(target).read_text(encoding="utf-8")))
