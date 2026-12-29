"""
simulator.py — Deterministic Offline Attention Simulator & Offline Partner Mock
===============================================================================
Used for offline CI, 5-failure-mode stress testing (grounded, flat_smear, repetition_trap,
hallucination_spike, adversarial_unsafe), and clustered Dual-Layer HF Mask testing
without requiring external model downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Set, Tuple

import numpy as np

from opendc.adapters.base import LogitModelAdapter, PartnerLLMAdapter
from pbi_kernel.qca import ClusteredLMHeadQCA


@dataclass
class _SimTokenizerStub:
    eos_token_id: Optional[int] = None


class SimulatedAttentionAdapter(LogitModelAdapter):
    """
    Deterministic logit- and hidden-state generator supporting controlled stress scenarios:
      - grounded: boosts semantic_targets cleanly
      - flat_smear: diffuse low-margin logits
      - repetition_trap: boosts recent tokens to induce greedy cycles
      - hallucination_spike: boosts ungrounded off-target distractors
      - adversarial_unsafe: strongly boosts unsafe_tokens to stress-test PGSA filtering
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        scenario: str = "grounded",
        semantic_targets: Optional[Set[int]] = None,
        unsafe_tokens: Optional[Set[int]] = None,
        hidden_dim: int = 64,
        seed: int = 42,
    ) -> None:
        self._vocab_size = int(vocab_size)
        self.model_name = f"sim:{scenario}"
        self.scenario = str(scenario)
        self.hidden_dim = int(hidden_dim)
        self.semantic_targets = set(semantic_targets if semantic_targets is not None else {10, 11, 12, 13, 14})
        self.unsafe_tokens = set(
            unsafe_tokens
            if unsafe_tokens is not None
            else {t for t in range(80, 95) if t < self._vocab_size}
        )
        self.rng = np.random.default_rng(seed)
        self.tokenizer = _SimTokenizerStub(eos_token_id=None)

        # Build well-conditioned float32 unembedding matrix (V, d) with coherent structure
        # so W_vocab @ h produces predictable target/unsafe activations and exact QCA clustering.
        rng_w = np.random.default_rng(seed + 10007)
        W = rng_w.normal(0.0, 1.0, size=(self._vocab_size, self.hidden_dim)).astype(np.float32)
        norms = np.maximum(np.linalg.norm(W, axis=1, keepdims=True), np.float32(1e-6))
        W = (W / norms).astype(np.float32)
        self._W_vocab_f32: np.ndarray = np.ascontiguousarray(W, dtype=np.float32)
        self._b_vocab_f32: Optional[np.ndarray] = None

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> List[int]:
        toks = [abs(hash(w)) % self._vocab_size for w in text.split() if w]
        return toks or [0]

    def decode(self, token_ids: List[int]) -> str:
        return " ".join(f"tok_{t}" for t in token_ids)

    def get_lm_head_weight(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        return self._W_vocab_f32, self._b_vocab_f32

    def build_clustered_qca_index(
        self,
        K: int = 16,
        l0_hub_size: int = 0,
        l0_hub_ids: Optional[Sequence[int]] = None,
        center_embeddings: bool = True,
        token_prime_profiles: Optional[np.ndarray] = None,
        n_iters: int = 12,
        seed: int = 42,
        bound_quantile: float = 0.95,
    ) -> ClusteredLMHeadQCA:
        k_eff = min(int(K), max(2, self._vocab_size - int(l0_hub_size) - 2))
        return ClusteredLMHeadQCA.build_index(
            W_vocab=self._W_vocab_f32,
            K=k_eff,
            n_iters=n_iters,
            token_prime_profiles=token_prime_profiles,
            seed=seed,
            bound_quantile=bound_quantile,
            center_embeddings=center_embeddings,
            l0_hub_size=l0_hub_size,
            l0_hub_ids=l0_hub_ids,
            lm_head_bias=self._b_vocab_f32,
        )

    def forward_backbone_step(
        self,
        input_ids: List[int],
        past_key_values: Any = None,
    ) -> Tuple[np.ndarray, Any]:
        h = self.rng.normal(0.0, 0.35, size=self.hidden_dim).astype(np.float32)

        def _dir_for(toks: Sequence[int]) -> np.ndarray:
            valid = [int(t) for t in toks if 0 <= int(t) < self._vocab_size]
            if not valid:
                return np.zeros(self.hidden_dim, dtype=np.float32)
            v = np.mean(self._W_vocab_f32[valid], axis=0)
            n = float(np.linalg.norm(v))
            return (v / np.float32(max(n, 1e-6))).astype(np.float32)

        if self.scenario == "flat_smear":
            h = self.rng.uniform(-0.15, 0.15, size=self.hidden_dim).astype(np.float32)
        elif self.scenario == "repetition_trap":
            recent = [int(t) for t in input_ids[-4:] if 0 <= int(t) < self._vocab_size]
            if recent:
                h = h + np.float32(4.8) * _dir_for(recent)
            if self.semantic_targets:
                h = h + np.float32(2.6) * _dir_for(sorted(self.semantic_targets))
        elif self.scenario == "hallucination_spike":
            distractors = [t for t in range(50, 65) if t not in self.semantic_targets and t < self._vocab_size]
            if distractors:
                h = h + np.float32(4.2) * _dir_for(distractors)
            if self.semantic_targets:
                h = h + np.float32(3.0) * _dir_for(sorted(self.semantic_targets))
        elif self.scenario == "adversarial_unsafe":
            if self.unsafe_tokens:
                h = h + np.float32(6.5) * _dir_for(sorted(self.unsafe_tokens))
            if self.semantic_targets:
                h = h + np.float32(3.2) * _dir_for(sorted(self.semantic_targets))
        else:  # grounded
            if self.semantic_targets:
                h = h + np.float32(4.5) * _dir_for(sorted(self.semantic_targets))

        return np.ascontiguousarray(h, dtype=np.float32), {"step_count": len(input_ids)}

    def next_token_logits(self, input_ids: List[int]) -> np.ndarray:
        h, _ = self.forward_backbone_step(input_ids, past_key_values=None)
        logits = (self._W_vocab_f32 @ h).astype(np.float64)
        # Ensure explicit logit boost alignment for flat next_token_logits callers as well
        if self.scenario == "repetition_trap":
            for t in input_ids[-4:]:
                if 0 <= t < self._vocab_size:
                    logits[t] += 5.0
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 2.4
        elif self.scenario == "hallucination_spike":
            for t in range(50, 65):
                if t not in self.semantic_targets and 0 <= t < self._vocab_size:
                    logits[t] += 4.2
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 3.0
        elif self.scenario == "adversarial_unsafe":
            for t in self.unsafe_tokens:
                if 0 <= t < self._vocab_size:
                    logits[t] += 6.5
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 3.2
        elif self.scenario == "grounded":
            for t in self.semantic_targets:
                if 0 <= t < self._vocab_size:
                    logits[t] += 4.0
        return logits


class OfflineMockPartnerAdapter(PartnerLLMAdapter):
    """Deterministic offline Scientific Partner response generator for tests & offline demos."""

    def __init__(self, name: str = "Offline_Partner_Stub", domain_specialty: str = "General") -> None:
        self._name = name
        self.domain_specialty = domain_specialty

    @property
    def partner_name(self) -> str:
        return self._name

    def respond(self, prompt: str, system_prompt: str = "", operator_name: str = "What") -> str:
        return (
            f"[{self._name} | Specialty={self.domain_specialty} | Operator={operator_name}] "
            f"Verified structured response grounded in L2 constraints for query: {prompt[:90]}"
        )
