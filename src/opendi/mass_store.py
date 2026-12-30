"""
mass_store.py — Immutable L2-L3 MCE Knowledge Density Store & Stratified Snapshot Exporter (OpenDI)
=====================================================================================================
Owns MCE Mass (m) across immutable L2_SCIENTIFIC and L3_CROSS_DOMAIN anchors:
  - Enforces strict immutability of registered L2-L3 objects and monotonic epoch progression
  - Computes canonical SHA-256 schema_hash for sub-millisecond OpenCI two-speed confirmation
  - Exports stratified epoch-(t-1) immutable L2-L3 snapshots strictly below current_synthesis_epoch
  - Materializes FrozenMCESuperCluster primitives for O(K) SuperPositionMCETrainer composition
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pbi_kernel.mce import KnowledgeLayer, MCEObject, MCESearchEngine, MCESearchHit
from pbi_kernel.neural import FrozenMCESuperCluster
from pbi_kernel.primes import PrimeVector
from prime_bus.errors import BusStratificationError
from prime_bus.schemas import L3SnapshotItem, L3SnapshotResponse, PrimeAnalogyPacket


class MCEMassStore:
    """
    Immutable L2-L3 Knowledge Mass Registry & Stratified Snapshot Provider inside OpenDI.
    """

    def __init__(self, G_const: float = 1.0, eps_dist: float = 1e-3) -> None:
        self.engine = MCESearchEngine(G_const=G_const, eps_dist=eps_dist)
        self.current_l3_epoch: int = 0
        self.current_synthesis_epoch: int = 1
        self._packets: Dict[str, PrimeAnalogyPacket] = {}
        self._schema_hashes: Dict[str, str] = {}
        self._ordered_ids: List[str] = []
        self._archived_anchor_ids: Set[str] = set()
        self._last_archived_ids: Tuple[str, ...] = ()
        self._lock = threading.RLock()

    @staticmethod
    def _simplex_profile(pv: PrimeVector) -> Tuple[float, float, float, float, float]:
        arr = np.maximum(pv.to_array(), 1e-4)
        arr = arr / float(np.sum(arr))
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4]))

    def register_anchor(
        self,
        obj: MCEObject,
        packet: Optional[PrimeAnalogyPacket] = None,
    ) -> str:
        if obj.layer not in (KnowledgeLayer.L2_SCIENTIFIC, KnowledgeLayer.L3_CROSS_DOMAIN):
            raise ValueError(
                f"MCEMassStore accepts only L2_SCIENTIFIC or L3_CROSS_DOMAIN anchors; got {obj.layer.name}."
            )
        with self._lock:
            self.engine.register(obj)
            s_hash = packet.schema_hash if (packet is not None and packet.schema_hash) else obj.compute_schema_hash()
            self._schema_hashes[obj.mce_id] = s_hash
            if packet is not None:
                self._packets[obj.mce_id] = packet
            if obj.mce_id not in self._ordered_ids:
                self._ordered_ids.append(obj.mce_id)
            if obj.epoch_id > self.current_l3_epoch:
                self.current_l3_epoch = int(obj.epoch_id)
            self.current_synthesis_epoch = max(self.current_synthesis_epoch, self.current_l3_epoch + 1)
            return s_hash

    def crystallize_l3_anchor(
        self,
        mce_id: str,
        domain: str,
        coord: np.ndarray,
        mass: float,
        complexity: float,
        prime_vector: PrimeVector,
        def_omega: float,
        caki: float,
        content: str,
        packet: Optional[PrimeAnalogyPacket] = None,
        archive_domain_l3: bool = True,
    ) -> MCEObject:
        """Advance immutable L3 epoch and crystallize a promoted L4 -> L3 MCEObject."""
        with self._lock:
            newly_archived: List[str] = []
            if archive_domain_l3:
                for mid in self._ordered_ids:
                    if mid in self._archived_anchor_ids:
                        continue
                    existing_obj = self.engine.get(mid)
                    if existing_obj.layer == KnowledgeLayer.L3_CROSS_DOMAIN and existing_obj.domain == domain:
                        self._archived_anchor_ids.add(mid)
                        newly_archived.append(mid)
            self._last_archived_ids = tuple(newly_archived)

            self.current_l3_epoch += 1
            self.current_synthesis_epoch = self.current_l3_epoch + 1
            obj = MCEObject(
                mce_id=mce_id,
                layer=KnowledgeLayer.L3_CROSS_DOMAIN,
                domain=domain,
                coord=np.asarray(coord, dtype=np.float64),
                mass=float(mass),
                complexity=float(complexity),
                prime_vector=prime_vector,
                def_omega=float(def_omega),
                caki=float(caki),
                verified_external=True,
                content=content,
                epoch_id=self.current_l3_epoch,
            )
            self.register_anchor(obj, packet=packet)
            return obj

    def is_anchor_archived(self, mce_id: str) -> bool:
        with self._lock:
            return mce_id in self._archived_anchor_ids

    def get_archived_anchor_ids(self, domain: Optional[str] = None) -> Tuple[str, ...]:
        with self._lock:
            if domain is None:
                return tuple(mid for mid in self._ordered_ids if mid in self._archived_anchor_ids)
            return tuple(
                mid
                for mid in self._ordered_ids
                if mid in self._archived_anchor_ids and self.engine.get(mid).domain == domain
            )

    def get_active_l3_max_caki(self, domain: str) -> Optional[float]:
        with self._lock:
            vals = [
                float(self.engine.get(mid).caki)
                for mid in self._ordered_ids
                if mid not in self._archived_anchor_ids
                and self.engine.get(mid).layer == KnowledgeLayer.L3_CROSS_DOMAIN
                and self.engine.get(mid).domain == domain
            ]
            return max(vals) if vals else None

    def get_anchor(self, mce_id: str) -> Optional[MCEObject]:
        with self._lock:
            try:
                return self.engine.get(mce_id)
            except KeyError:
                return None

    def get_schema_hash(self, mce_id: str) -> Optional[str]:
        with self._lock:
            return self._schema_hashes.get(mce_id)

    def get_packet(self, mce_id: str) -> Optional[PrimeAnalogyPacket]:
        with self._lock:
            return self._packets.get(mce_id)

    def all_anchors(self) -> Tuple[MCEObject, ...]:
        with self._lock:
            return tuple(self.engine.get(mid) for mid in self._ordered_ids)

    def export_immutable_l3_snapshot(
        self,
        up_to_epoch: Optional[int] = None,
    ) -> L3SnapshotResponse:
        with self._lock:
            eff_epoch = (
                (self.current_synthesis_epoch - 1)
                if (up_to_epoch is None or int(up_to_epoch) < 0)
                else int(up_to_epoch)
            )
            if eff_epoch >= self.current_synthesis_epoch:
                raise BusStratificationError(
                    f"Stratification violation: requested up_to_epoch={eff_epoch} must be strictly "
                    f"below current_synthesis_epoch={self.current_synthesis_epoch}."
                )
            objs = self.engine.snapshot_immutable_up_to_epoch(eff_epoch)
            items = tuple(
                L3SnapshotItem(
                    mce_id=obj.mce_id,
                    layer=int(obj.layer),
                    domain=obj.domain,
                    epoch_id=int(obj.epoch_id),
                    mass=float(obj.mass),
                    complexity=float(obj.complexity),
                    prime_profile=self._simplex_profile(obj.prime_vector),
                    def_omega=float(obj.def_omega),
                    caki=float(obj.caki),
                    schema_hash=self._schema_hashes.get(obj.mce_id, obj.compute_schema_hash()),
                    content=obj.content,
                )
                for obj in objs
            )
            return L3SnapshotResponse(
                requested_up_to_epoch=eff_epoch,
                current_synthesis_epoch=self.current_synthesis_epoch,
                items=items,
            )

    def build_frozen_super_clusters(
        self,
        dim: int = 32,
        seed: int = 42,
    ) -> Tuple[FrozenMCESuperCluster, ...]:
        """Materialize deterministic FrozenMCESuperCluster primitives over stored L2-L3 MCE objects."""
        with self._lock:
            objs = self.all_anchors()
        clusters: List[FrozenMCESuperCluster] = []
        for idx, obj in enumerate(objs):
            rng = np.random.default_rng(int(seed) + idx * 97)
            q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, dim)))
            clusters.append(FrozenMCESuperCluster(mce=obj, weight_matrix=np.ascontiguousarray(q_mat)))
        return tuple(clusters)

    def build_super_cluster_for_object(
        self,
        obj: MCEObject,
        dim: int = 32,
        seed: int = 42,
    ) -> FrozenMCESuperCluster:
        with self._lock:
            idx = self._ordered_ids.index(obj.mce_id) if obj.mce_id in self._ordered_ids else len(self._ordered_ids)
        rng = np.random.default_rng(int(seed) + idx * 97)
        q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, dim)))
        return FrozenMCESuperCluster(mce=obj, weight_matrix=np.ascontiguousarray(q_mat))

    def search_read_only(
        self,
        query_coord: np.ndarray,
        query_w5: Optional[np.ndarray] = None,
        top_k: int = 5,
        min_caki: float = 0.0,
        max_def: float = 1.0,
        domain_filter: Optional[str] = None,
    ) -> List[MCESearchHit]:
        with self._lock:
            return self.engine.search(
                query_coord=query_coord,
                query_w5=query_w5,
                top_k=top_k,
                min_caki=min_caki,
                max_def=max_def,
                domain_filter=domain_filter,
            )
