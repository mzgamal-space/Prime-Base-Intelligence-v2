"""
opendc.hf_mask — Dual-Layer Hugging Face Mask (Outer Policy/Sovereignty + Inner Token Mask)
=============================================================================================
"""

from opendc.hf_mask.dual_mask import DualLayerHFMask, ModelProfileEntry
from opendc.hf_mask.inner_token_mask import (
    CurryHowardFDSAWrapper,
    DefaultReferenceProofLookup,
    InnerTokenMask,
    PreparedQueryContext,
    ProofLookup,
    TypedClusteredGenerationResult,
    TypedExecutionOutcome,
    verify_phase4_bifurcation_state,
)
from opendc.hf_mask.outer_policy_mask import OuterHFMask, OuterPolicyAudit

__all__ = [
    "OuterHFMask",
    "OuterPolicyAudit",
    "ProofLookup",
    "DefaultReferenceProofLookup",
    "PreparedQueryContext",
    "TypedExecutionOutcome",
    "TypedClusteredGenerationResult",
    "CurryHowardFDSAWrapper",
    "InnerTokenMask",
    "verify_phase4_bifurcation_state",
    "ModelProfileEntry",
    "DualLayerHFMask",
]
