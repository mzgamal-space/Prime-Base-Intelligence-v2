"""Neural-symbolic primitives: OO-LLM-NN MCE Super Cluster trainer and KAN O(1) LUT."""

from pbi_kernel.neural.kan_lut import (
    CrystallizedKANPrimitive,
    EnoughThinkingController,
    EnoughThinkingState,
    run_kan_lut_benchmark,
)
from pbi_kernel.neural.oo_llm_nn import (
    FrozenMCESuperCluster,
    FrozenSuperCluster,
    MCECompositionResult,
    SuperPositionCluster,
    SuperPositionMCETrainer,
    run_oo_llm_nn_scaling_benchmark,
)

__all__ = [
    "EnoughThinkingState",
    "EnoughThinkingController",
    "CrystallizedKANPrimitive",
    "run_kan_lut_benchmark",
    "FrozenSuperCluster",
    "FrozenMCESuperCluster",
    "MCECompositionResult",
    "SuperPositionCluster",
    "SuperPositionMCETrainer",
    "run_oo_llm_nn_scaling_benchmark",
]
