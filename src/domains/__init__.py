"""
domains — OpenCI-Facing Domain Case-Study Packs (PBI v2.0.0)
============================================================
Modular domain packs plugged strictly into OpenCI (Tier 4), leaving opengi, opendi,
and opendc 100% domain-agnostic across prime_bus.
"""

from domains.economics import (
    BASKET_NAMES,
    BiophysicalAbundanceAuditResult,
    CoExAuditResult,
    ConspiracySIRAuditResult,
    FiscalZakatAuditResult,
    FiveBasketKKTAuditResult,
    WisdomEconomyAuditResult,
    audit_biophysical_finitude_abundance,
    audit_coex_antimonopoly,
    audit_conspiracy_sir_damping,
    audit_fiscal_dwl_and_zakat,
    audit_five_basket_kkt_hedge,
    audit_wisdom_economy_coupling,
    build_economics_proof_terms,
    build_economics_readonly_entries,
    build_economics_requirement_profiles,
)
from domains.genomics import (
    CODON_TABLE,
    DNA_ALPHABET,
    STOP_CODONS,
    DNAAuditResult,
    DNACodonFrameTypeMachine,
    audit_dna_sequence,
    build_genomics_packet,
    build_genomics_proof_terms,
    build_genomics_readonly_entries,
    build_genomics_requirement_profiles,
    clean_dna,
    load_grch38_fixture,
    translate_dna,
)

__all__ = [
    # Genomics (OpenCI case study)
    "DNA_ALPHABET",
    "STOP_CODONS",
    "CODON_TABLE",
    "clean_dna",
    "translate_dna",
    "DNAAuditResult",
    "audit_dna_sequence",
    "DNACodonFrameTypeMachine",
    "build_genomics_proof_terms",
    "build_genomics_packet",
    "build_genomics_requirement_profiles",
    "build_genomics_readonly_entries",
    "load_grch38_fixture",
    # Pillar-8 Economics & Governance (OpenCI pack)
    "BASKET_NAMES",
    "CoExAuditResult",
    "FiveBasketKKTAuditResult",
    "FiscalZakatAuditResult",
    "BiophysicalAbundanceAuditResult",
    "ConspiracySIRAuditResult",
    "WisdomEconomyAuditResult",
    "audit_coex_antimonopoly",
    "audit_five_basket_kkt_hedge",
    "audit_fiscal_dwl_and_zakat",
    "audit_biophysical_finitude_abundance",
    "audit_conspiracy_sir_damping",
    "audit_wisdom_economy_coupling",
    "build_economics_proof_terms",
    "build_economics_requirement_profiles",
    "build_economics_readonly_entries",
]
