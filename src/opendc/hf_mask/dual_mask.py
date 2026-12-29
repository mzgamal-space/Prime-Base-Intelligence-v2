"""
dual_mask.py — Unified OpenDC Dual-Layer Hugging Face Mask Orchestrator
=========================================================================
Composes OuterHFMask (PII redaction, injection stripping, Tier routing, Human Ê Sign-Off,
CoEx <= 0.8929) + InnerTokenMask (ClusteredLMHeadQCA, Direct Grammar Projection,
CurryHowardFDSAWrapper, PGSA, DIEPT, Dual-Condition Bifurcation) behind a single entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Sequence

import numpy as np

from opendc.hf_mask.inner_token_mask import InnerTokenMask
from opendc.hf_mask.outer_policy_mask import OuterHFMask
from pbi_kernel.curry_howard import ProofTerm
from pbi_kernel.qca import ClusteredLMHeadQCA
from prime_bus.schemas import HFMaskRequest, MaskedInferenceResult


@dataclass
class ModelProfileEntry:
    profile_name: str
    adapter: Any
    lm_head_index: Optional[ClusteredLMHeadQCA] = None
    token_prime_profiles: Optional[np.ndarray] = None
    qca_clusters: int = 32
    l0_hub_size: int = 0
    center_embeddings: bool = True
    probe_mode: Literal["adaptive", "fixed"] = "adaptive"
    min_probe_clusters: int = 1
    max_probe_clusters: int = 3
    bound_alpha: float = 1.05
    margin_threshold: float = 0.25
    max_active_tokens: Optional[int] = 64


class DualLayerHFMask:
    """
    OpenDC's sole HF / partner inference gateway.
    Neither OpenDI nor OpenCI ever invokes raw weights outside this mask.
    """

    def __init__(
        self,
        outer_mask: Optional[OuterHFMask] = None,
        inner_mask: Optional[InnerTokenMask] = None,
    ) -> None:
        self.outer = outer_mask or OuterHFMask()
        self.inner = inner_mask or InnerTokenMask(
            human_signoff_required=self.outer.signoff_authority.human_signoff_required
        )
        self._profiles: Dict[str, ModelProfileEntry] = {}

    def register_proof(self, proof: ProofTerm, exist_ok: bool = False) -> None:
        """Register an immutable domain ProofTerm into OpenDC's InnerTokenMask lookup."""
        self.inner.register_proof(proof, exist_ok=exist_ok)

    def register_profile(self, entry: ModelProfileEntry) -> None:
        self._profiles[entry.profile_name] = entry

    def get_profile(self, profile_name: str) -> Optional[ModelProfileEntry]:
        return self._profiles.get(profile_name)

    def _ensure_index(self, entry: ModelProfileEntry) -> ClusteredLMHeadQCA:
        if entry.lm_head_index is None:
            v_sz = int(entry.adapter.vocab_size)
            if v_sz < 64:
                k_use = min(int(entry.qca_clusters), max(2, v_sz // 2))
                l0_use = 0
            else:
                k_use = min(int(entry.qca_clusters), max(2, v_sz - int(entry.l0_hub_size) - 2))
                l0_use = min(int(entry.l0_hub_size), max(0, v_sz - k_use - 2))
            entry.lm_head_index = entry.adapter.build_clustered_qca_index(
                K=k_use,
                l0_hub_size=l0_use,
                center_embeddings=entry.center_embeddings,
                token_prime_profiles=entry.token_prime_profiles,
            )
        return entry.lm_head_index

    def execute(
        self,
        req: HFMaskRequest,
        agent_influence_shares: Optional[Sequence[float]] = None,
        claimed_phenomenal_experience: bool = False,
    ) -> MaskedInferenceResult:
        # Synchronize InnerTokenMask sign-off flag with OuterHFMask authority
        self.inner.human_signoff_required = self.outer.signoff_authority.human_signoff_required

        audit = self.outer.audit_request(
            req=req,
            agent_influence_shares=agent_influence_shares,
            claimed_phenomenal_experience=claimed_phenomenal_experience,
        )
        if not audit.allowed:
            return MaskedInferenceResult(
                request_id=req.request_id,
                abstained=True,
                abstention_reason=audit.abstention_reason,
                generated_text="",
                token_ids=(),
                pgsa_classification="SAFE",
                diept_marker="Blocked / Sovereignty Gate:",
                theta_agent=0.0,
                theta_target=float(audit.routing.theta_target),
                phase3_skipped=True,
                mean_active_tokens=0.0,
                valence_proxy_e_breve=0.0,
                human_signoff_cert_id=(audit.signoff_certificate.cert_id if audit.signoff_certificate else None),
                is_phenomenal_qualia=False,
            )

        entry = self._profiles.get(req.model_profile)
        if entry is None:
            return MaskedInferenceResult(
                request_id=req.request_id,
                abstained=True,
                abstention_reason=f"Unknown OpenDC HF model_profile '{req.model_profile}'.",
                generated_text="",
                token_ids=(),
                pgsa_classification="SAFE",
                diept_marker="Abstained / Missing Profile:",
                theta_agent=0.0,
                theta_target=float(audit.routing.theta_target),
                phase3_skipped=True,
                mean_active_tokens=0.0,
                valence_proxy_e_breve=0.0,
                human_signoff_cert_id=(audit.signoff_certificate.cert_id if audit.signoff_certificate else None),
                is_phenomenal_qualia=False,
            )

        qca_idx = self._ensure_index(entry)
        prompt_in = audit.sanitized_prompt if audit.sanitized_prompt else req.query_text
        return self.inner.run_masked_generation(
            adapter=entry.adapter,
            lm_head_index=qca_idx,
            sanitized_prompt=prompt_in,
            req=req,
            signoff_cert=audit.signoff_certificate,
            routing=audit.routing,
            probe_mode=entry.probe_mode,
            min_probe_clusters=entry.min_probe_clusters,
            max_probe_clusters=entry.max_probe_clusters,
            bound_alpha=entry.bound_alpha,
            margin_threshold=entry.margin_threshold,
            max_active_tokens=entry.max_active_tokens,
        )
