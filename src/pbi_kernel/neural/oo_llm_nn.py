"""
oo_llm_nn.py — Object-Oriented LLM Neural Network (OO-LLM-NN) & MCE Super Cluster Trainer
=========================================================================================
Demonstrates Frozen Super Clusters (L0-L3 verified primitives / MCE objects) combined
with lightweight mutable Super Position Clusters (O(K) composition updates vs. O(d^2)
dense backpropagation).

v2.0.0 adds FrozenMCESuperCluster & SuperPositionMCETrainer:
  While base Hugging Face weights remain zero-retraining (frozen), OpenDI / OO-LLM-NN
  explicitly trains lightweight O(K) Super Cluster composition weights on HOW TO USE
  crystallized MCE clusters for NEW knowledge, supporting dynamic addition of newly
  promoted L2-L3 MCE clusters without destroying prior primitives.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from pbi_kernel.mce import KnowledgeLayer, MCEObject


@dataclass(frozen=True)
class FrozenSuperCluster:
    """Immutable L1/L2 verified primitive transform matrix."""

    name: str
    weight_matrix: np.ndarray  # shape (d, d)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight_matrix


@dataclass(frozen=True)
class FrozenMCESuperCluster:
    """
    Binds an immutable MCEObject (L0-L3 Mass, Complexity, CAKI, PrimeVector) to a frozen
    primitive transform matrix for O(K) new-knowledge SuperPosition composition training.
    """

    mce: MCEObject
    weight_matrix: np.ndarray  # shape (d, d)

    def __post_init__(self) -> None:
        if self.mce.layer > KnowledgeLayer.L3_CROSS_DOMAIN:
            raise ValueError(
                f"FrozenMCESuperCluster requires immutable L0-L3 MCEObject; got {self.mce.layer.name}."
            )

    @property
    def name(self) -> str:
        return self.mce.mce_id

    @property
    def mass_caki_weight(self) -> float:
        return float(self.mce.mass * self.mce.caki / (1.0 + self.mce.def_omega))

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight_matrix


class SuperPositionCluster:
    """
    Mutable composition layer over K frozen Super Clusters:
      y = sum_{k=1}^K w_k * (x @ M_k)
    Only the K scalar composition weights w_k are updated (O(K) = O(N) vs O(d^2) dense).
    """

    def __init__(self, primitives: List[FrozenSuperCluster], lr: float = 0.25) -> None:
        self.primitives = primitives
        self.K = len(primitives)
        self.weights = np.full(self.K, 1.0 / max(1, self.K), dtype=np.float64)
        self.lr = float(lr)

    def forward(self, x: np.ndarray) -> np.ndarray:
        basis_outs = np.stack([p.forward(x) for p in self.primitives], axis=0)
        return np.tensordot(self.weights, basis_outs, axes=(0, 0))

    def train_composition(self, x: np.ndarray, y_target: np.ndarray, steps: int = 40) -> List[float]:
        basis_outs = np.stack([p.forward(x) for p in self.primitives], axis=0)
        losses: List[float] = []
        for _ in range(steps):
            pred = np.tensordot(self.weights, basis_outs, axes=(0, 0))
            diff = pred - y_target
            loss = float(np.mean(diff * diff))
            losses.append(loss)
            grad = np.array([2.0 * np.mean(diff * basis_outs[k]) for k in range(self.K)], dtype=np.float64)
            self.weights -= self.lr * grad
        return losses


@dataclass(frozen=True)
class MCECompositionResult:
    task_id: str
    num_clusters: int
    trainable_params: int
    dense_equivalent_params: int
    param_reduction_ratio: float
    initial_mse: float
    final_mse: float
    steps_run: int
    learned_weights: Tuple[float, ...]
    cluster_ids: Tuple[str, ...]
    elapsed_ms: float


class SuperPositionMCETrainer:
    """
    Trains O(K) Super Cluster composition heads over crystallized FrozenMCESuperCluster
    primitives so PBI learns how to use MCE knowledge objects for NEW knowledge tasks
    without altering frozen HF weights or overwriting immutable L0-L3 clusters.
    """

    def __init__(
        self,
        clusters: Sequence[FrozenMCESuperCluster],
        lr: float = 0.40,
    ) -> None:
        if not clusters:
            raise ValueError("SuperPositionMCETrainer requires at least one FrozenMCESuperCluster.")
        self.clusters: List[FrozenMCESuperCluster] = list(clusters)
        self.dim = int(self.clusters[0].weight_matrix.shape[0])
        for cl in self.clusters:
            if cl.weight_matrix.shape != (self.dim, self.dim):
                raise ValueError(f"Mismatched cluster matrix shape {cl.weight_matrix.shape}; expected ({self.dim}, {self.dim}).")
        self.lr = float(lr)
        self.task_heads: Dict[str, np.ndarray] = {}
        self._init_default_weights()

    def _init_default_weights(self) -> np.ndarray:
        raw = np.array([max(1e-6, c.mass_caki_weight) for c in self.clusters], dtype=np.float64)
        return raw / float(np.sum(raw))

    def add_new_mce_cluster(self, cluster: FrozenMCESuperCluster) -> None:
        """Append a newly crystallized L2-L3 MCE Super Cluster without forgetting existing task heads."""
        if cluster.weight_matrix.shape != (self.dim, self.dim):
            raise ValueError(f"Expected matrix shape ({self.dim}, {self.dim}); got {cluster.weight_matrix.shape}.")
        if any(c.name == cluster.name for c in self.clusters):
            raise ValueError(f"Cluster '{cluster.name}' already registered.")
        self.clusters.append(cluster)
        for task_id, w in list(self.task_heads.items()):
            self.task_heads[task_id] = np.concatenate([w, np.array([0.0], dtype=np.float64)])

    def forward(self, task_id: str, x: np.ndarray) -> np.ndarray:
        weights = self.task_heads[task_id]
        basis_outs = np.stack([c.forward(x) for c in self.clusters], axis=0)
        return np.tensordot(weights, basis_outs, axes=(0, 0))

    def train_for_new_knowledge(
        self,
        task_id: str,
        x: np.ndarray,
        y_target: np.ndarray,
        max_steps: int = 80,
        tol_mse: float = 1e-6,
    ) -> MCECompositionResult:
        """Learn O(K) composition weights w over frozen MCE clusters for a new knowledge task."""
        t0 = time.perf_counter()
        weights = self.task_heads.get(task_id)
        if weights is None or len(weights) != len(self.clusters):
            weights = self._init_default_weights()

        basis_outs = np.stack([c.forward(x) for c in self.clusters], axis=0)  # (K, B, d)
        K = len(self.clusters)
        initial_mse = 0.0
        final_mse = 0.0
        steps_run = 0

        for step in range(1, max_steps + 1):
            steps_run = step
            pred = np.tensordot(weights, basis_outs, axes=(0, 0))
            diff = pred - y_target
            mse = float(np.mean(diff * diff))
            if step == 1:
                initial_mse = mse
            final_mse = mse
            if mse <= tol_mse:
                break
            grad = np.array([2.0 * np.mean(diff * basis_outs[k]) for k in range(K)], dtype=np.float64)
            weights = weights - self.lr * grad

        self.task_heads[task_id] = weights.copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dense_params = self.dim * self.dim
        return MCECompositionResult(
            task_id=task_id,
            num_clusters=K,
            trainable_params=K,
            dense_equivalent_params=dense_params,
            param_reduction_ratio=float(dense_params / max(1, K)),
            initial_mse=initial_mse,
            final_mse=final_mse,
            steps_run=steps_run,
            learned_weights=tuple(float(v) for v in weights),
            cluster_ids=tuple(c.name for c in self.clusters),
            elapsed_ms=elapsed_ms,
        )


def run_oo_llm_nn_scaling_benchmark(dim: int = 32, n_clusters: int = 6, batch_size: int = 64, seed: int = 42) -> Dict[str, float]:
    """Compare SuperPositionCluster O(K) composition weights vs. dense O(d^2) GD."""
    rng = np.random.default_rng(seed)
    primitives: List[FrozenSuperCluster] = []
    for k in range(n_clusters):
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        primitives.append(FrozenSuperCluster(f"SC_{k}", q))

    true_w = np.array([0.55, -0.25, 0.40, 0.15, -0.10, 0.25][:n_clusters], dtype=np.float64)
    if len(true_w) < n_clusters:
        true_w = rng.normal(0.0, 0.4, size=n_clusters)

    X = rng.normal(size=(batch_size, dim))
    Y = np.zeros_like(X)
    for w, p in zip(true_w, primitives):
        Y += w * p.forward(X)

    sp = SuperPositionCluster(primitives, lr=0.45)
    t0 = time.perf_counter()
    sp_losses = sp.train_composition(X, Y, steps=50)
    oo_ms = (time.perf_counter() - t0) * 1000.0
    oo_params = n_clusters

    W_dense = np.zeros((dim, dim), dtype=np.float64)
    t1 = time.perf_counter()
    dense_losses: List[float] = []
    for _ in range(50):
        pred = X @ W_dense
        diff = pred - Y
        dense_losses.append(float(np.mean(diff * diff)))
        grad_W = (2.0 / (batch_size * dim)) * (X.T @ diff)
        W_dense -= 0.45 * grad_W
    dense_ms = (time.perf_counter() - t1) * 1000.0
    dense_params = dim * dim

    return {
        "dim": float(dim),
        "n_clusters": float(n_clusters),
        "oo_params": float(oo_params),
        "dense_params": float(dense_params),
        "param_reduction_ratio": float(dense_params / max(1, oo_params)),
        "oo_final_mse": float(sp_losses[-1]),
        "dense_final_mse": float(dense_losses[-1]),
        "oo_time_ms": float(oo_ms),
        "dense_time_ms": float(dense_ms),
    }
