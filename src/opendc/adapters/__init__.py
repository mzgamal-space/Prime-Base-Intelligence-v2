"""
opendc.adapters — Exclusive Model & API Adapter Registry Behind OpenDC Dual-Layer HF Mask
===========================================================================================
"""

from opendc.adapters.api_partner import HAS_HTTPX, GeminiPartnerAdapter, OpenAICompatiblePartnerAdapter
from opendc.adapters.base import LogitModelAdapter, PartnerLLMAdapter
from opendc.adapters.huggingface import (
    HAS_HF,
    ClusteredGenerationResult,
    HuggingFaceLogitAdapter,
    SteeredGenerationResult,
)
from opendc.adapters.simulator import OfflineMockPartnerAdapter, SimulatedAttentionAdapter

__all__ = [
    "LogitModelAdapter",
    "PartnerLLMAdapter",
    "SimulatedAttentionAdapter",
    "OfflineMockPartnerAdapter",
    "HAS_HF",
    "HuggingFaceLogitAdapter",
    "SteeredGenerationResult",
    "ClusteredGenerationResult",
    "HAS_HTTPX",
    "OpenAICompatiblePartnerAdapter",
    "GeminiPartnerAdapter",
]
