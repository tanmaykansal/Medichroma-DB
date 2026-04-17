"""
medchroma/index_engine.py
-------------------------
Custom vector index implementations.

Classes
-------
BaseIndex          – abstract interface (add, search, delete, __len__)
FlatIndex          – exact brute-force cosine search
HNSWIndex          – simplified HNSW (arXiv:1603.09320)
IVFIndex           – cluster-based inverted file index
IndexRouter        – picks index type based on dynamic params & collection size

No chromadb or chroma-hnswlib imports anywhere in this module.
"""

from __future__ import annotations

import math
import random
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from medchroma.config import (
    ARTICLE_TYPE_DEFAULTS,
    AUTO_INDEX_THRESHOLD,
    INDEX_FLAT,
    INDEX_HNSW,
    INDEX_IVF,
    IVF_DEFAULT_N_CLUSTERS,
    IVF_DEFAULT_N_PROBE,
)
from medchroma.utils import batch_cosine_distances, cosine_distance


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseIndex(ABC):

    @abstractmethod
    def add(self, id_: str, vector: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, str]]:
        """Return list of (distance, id) sorted ascending by distance."""
        ...

    @abstractmethod
    def delete(self, id_: str) -> None: ...

    @abstractmethod
    def rebuild(self, ids: List[str], matrix: np.ndarray) -> None:
        """Bulk-load from existing data (used after storage restore)."""
        ...

    @abstractmethod
    def __len__(self) -> int: ...


# ---------------------------------------------------------------------------
# Flat index (brute-force, exact)
# ---------------------------------------------------------------------------

class FlatIndex(BaseIndex):
    """
    Exact nearest-neighbour search via vectorised cosine distance.
    O(N·D) per query; ideal for collections < AUTO_INDEX_THRESHOLD items.
    """

    def __init__(self) -> None:
        self._ids:    List[str]      = []
        self._matrix: np.ndarray     = np.empty((0,), dtype=np.float32)
        self._id_set: Set[str]        = set()
        self._lock = threading.RLock()

    def add(self, id_: str, vector: np.ndarray) -> None:
        with self._lock:
            vec = vector.astype(np.float32).reshape(1, -1)
            if id_ in self._id_set:
                idx = self._ids.index(id_)
                self._matrix[idx] = vec
                return
            self._ids.append(id_)
            self._id_set.add(id_)
            if self._matrix.ndim == 1 and self._matrix.size == 0:
                self._matrix = vec
            else:
                self._matrix = np.vstack([self._matrix, vec])

    def delete(self, id_: str) -> None:
        with self._lock:
            if id_ not in self._id_set:
                return
            idx = self._ids.index(id_)
            self._ids.pop(idx)
            self._id_set.discard(id_)
            self._matrix = np.delete(self._matrix, idx, axis=0)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, str]]:
        with self._lock:
            n = len(self._ids)
            if n == 0:
                return []
            dists = batch_cosine_distances(query, self._matrix)  # (N,)
            k_eff = min(k, n)
            top_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
            top_idx = top_idx[np.argsort(dists[top_idx])]
            return [(float(dists[i]), self._ids[i]) for i in top_idx]

    def rebuild(self, ids: List[str], matrix: np.ndarray) -> None:
        with self._lock:
            self._ids    = list(ids)
            self._id_set = set(ids)
            self._matrix = matrix.astype(np.float32) if len(matrix) else np.empty((0,), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)


# ---------------------------------------------------------------------------
# HNSW index (approximate, scalable)
# ---------------------------------------------------------------------------

class _HNSWNode:
    __slots__ = ("id", "vector", "level", "neighbors")

    def __init__(self, id_: str, vector: np.ndarray, level: int) -> None:
        self.id       = id_
        self.vector   = vector.astype(np.float32)
        self.level    = level
        # neighbors[layer] = list of neighbor ids
        self.neighbors: Dict[int, List[str]] = {i: [] for i in range(level + 1)}


class HNSWIndex(BaseIndex):
    """
    Hierarchical Navigable Small World graph index.

    Reference: Malkov & Yashunin (2018), arXiv:1603.09320.

    Parameters
    ----------
    M               : max edges per node per layer (except layer 0)
    ef_construction : candidate list size during insert
    ef_search       : candidate list size during search
    """

    def __init__(
        self,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 0,
    ) -> None:
        self.M               = M
        self.M0              = 2 * M          # layer-0 max edges
        self.ef_construction = ef_construction
        self.ef_search       = ef_search
        self._ml             = 1.0 / math.log(max(M, 2))  # level multiplier
        self._nodes: Dict[str, _HNSWNode] = {}
        self._entry_point: Optional[str] = None
        self._max_level      = 0
        self._lock           = threading.RLock()
        random.seed(seed)

    # ------------------------------------------------------------------
    #  Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dist(v1: np.ndarray, v2: np.ndarray) -> float:
        return cosine_distance(v1, v2)

    def _random_level(self) -> int:
        r = random.random()
        return int(-math.log(r + 1e-12) * self._ml)

    def _search_layer(
        self,
        query: np.ndarray,
        entry_points: List[str],
        ef: int,
        level: int,
    ) -> List[Tuple[float, str]]:
        """Greedy beam search on a single layer."""
        visited: Set[str] = set()
        # (dist, id) min-heap style via sorted lists (small ef)
        candidates: List[Tuple[float, str]] = []
        found: List[Tuple[float, str]] = []

        for ep in entry_points:
            if ep not in self._nodes:
                continue
            d = self._dist(query, self._nodes[ep].vector)
            candidates.append((d, ep))
            found.append((d, ep))
            visited.add(ep)

        candidates.sort()
        found.sort()

        while candidates:
            c_dist, c_id = candidates.pop(0)
            worst_found = found[-1][0] if found else math.inf

            if c_dist > worst_found:
                break

            for nb_id in self._nodes[c_id].neighbors.get(level, []):
                if nb_id in visited or nb_id not in self._nodes:
                    continue
                visited.add(nb_id)
                d = self._dist(query, self._nodes[nb_id].vector)
                worst = found[-1][0] if found else math.inf

                if d < worst or len(found) < ef:
                    candidates.append((d, nb_id))
                    candidates.sort()
                    found.append((d, nb_id))
                    found.sort()
                    if len(found) > ef:
                        found.pop()  # remove worst

        return found

    def _select_neighbors_heuristic(
        self,
        node_vec: np.ndarray,
        candidates: List[Tuple[float, str]],
        M: int,
    ) -> List[str]:
        """
        Simple neighbour selection: keep M closest that are also close to
        each other (diversity-aware pruning per HNSW paper §4.1).
        """
        # Sort by distance
        sorted_cands = sorted(candidates)
        result: List[str] = []
        for _, cid in sorted_cands:
            if len(result) >= M:
                break
            # Check diversity: accept if closer to query than to any accepted nb
            cnode = self._nodes.get(cid)
            if cnode is None:
                continue
            dominated = False
            for sel_id in result:
                sel_node = self._nodes.get(sel_id)
                if sel_node and self._dist(cnode.vector, sel_node.vector) < self._dist(node_vec, cnode.vector):
                    dominated = True
                    break
            if not dominated:
                result.append(cid)
        return result

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def add(self, id_: str, vector: np.ndarray) -> None:
        with self._lock:
            if id_ in self._nodes:
                self._nodes[id_].vector = vector.astype(np.float32)
                return

            level = self._random_level()
            node  = _HNSWNode(id_, vector, level)
            self._nodes[id_] = node

            if self._entry_point is None:
                self._entry_point = id_
                self._max_level   = level
                return

            ep = self._entry_point

            # Greedily descend from max level to level+1
            for lc in range(self._max_level, level, -1):
                results = self._search_layer(vector, [ep], 1, lc)
                if results:
                    ep = results[0][1]

            # Insert at each layer from min(level, max_level) down to 0
            for lc in range(min(level, self._max_level), -1, -1):
                M_lc = self.M0 if lc == 0 else self.M
                results = self._search_layer(vector, [ep], self.ef_construction, lc)
                selected = self._select_neighbors_heuristic(vector, results, M_lc)
                node.neighbors[lc] = selected

                # Add back-links; prune if needed
                for nb_id in selected:
                    nb_node = self._nodes.get(nb_id)
                    if nb_node is None:
                        continue
                    nb_neighbors = nb_node.neighbors.setdefault(lc, [])
                    if id_ not in nb_neighbors:
                        nb_neighbors.append(id_)
                        if len(nb_neighbors) > M_lc:
                            cands = [
                                (self._dist(nb_node.vector, self._nodes[n].vector), n)
                                for n in nb_neighbors
                                if n in self._nodes
                            ]
                            nb_node.neighbors[lc] = self._select_neighbors_heuristic(
                                nb_node.vector, cands, M_lc
                            )

                if results:
                    ep = results[0][1]

            if level > self._max_level:
                self._entry_point = id_
                self._max_level   = level

    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, str]]:
        with self._lock:
            if not self._nodes or self._entry_point is None:
                return []
            ep = self._entry_point

            # Descend to layer 1
            for lc in range(self._max_level, 0, -1):
                results = self._search_layer(query, [ep], 1, lc)
                if results:
                    ep = results[0][1]

            # Search at layer 0
            ef = max(self.ef_search, k)
            results = self._search_layer(query, [ep], ef, 0)
            results.sort()
            return results[:k]

    def delete(self, id_: str) -> None:
        with self._lock:
            if id_ not in self._nodes:
                return
            node = self._nodes.pop(id_)

            # Remove all back-references
            for level, neighbors in node.neighbors.items():
                for nb_id in neighbors:
                    nb = self._nodes.get(nb_id)
                    if nb and level in nb.neighbors:
                        nb.neighbors[level] = [n for n in nb.neighbors[level] if n != id_]

            if self._entry_point == id_:
                if self._nodes:
                    # Elect a new entry point with the highest level
                    best = max(self._nodes.values(), key=lambda n: n.level)
                    self._entry_point = best.id
                    self._max_level   = best.level
                else:
                    self._entry_point = None
                    self._max_level   = 0

    def rebuild(self, ids: List[str], matrix: np.ndarray) -> None:
        """Bulk re-insert from stored data (called on collection restore)."""
        with self._lock:
            self._nodes       = {}
            self._entry_point = None
            self._max_level   = 0
        for id_, vec in zip(ids, matrix):
            self.add(id_, vec)

    def __len__(self) -> int:
        return len(self._nodes)


# ---------------------------------------------------------------------------
# IVF index (approximate, cluster-based)
# ---------------------------------------------------------------------------

class IVFIndex(BaseIndex):
    """
    Inverted File Index: K-means clustering of database vectors, then
    search only the closest n_probe clusters at query time.

    Best for large static collections where rebuild cost is amortised.
    """

    def __init__(
        self,
        n_clusters: int = IVF_DEFAULT_N_CLUSTERS,
        n_probe: int    = IVF_DEFAULT_N_PROBE,
        max_iter: int   = 20,
    ) -> None:
        self.n_clusters  = n_clusters
        self.n_probe     = n_probe
        self.max_iter    = max_iter
        self._centroids: Optional[np.ndarray] = None   # (K, D)
        self._clusters:  Dict[int, List[str]]  = defaultdict(list)   # cluster → ids
        self._id_to_vec: Dict[str, np.ndarray] = {}
        self._id_to_clu: Dict[str, int]        = {}
        self._dirty      = True   # needs rebuild
        self._lock       = threading.RLock()

    # ------------------------------------------------------------------
    #  Clustering helpers
    # ------------------------------------------------------------------

    def _kmeans(self, matrix: np.ndarray, k: int) -> np.ndarray:
        """Mini Lloyd's algorithm (no scipy needed)."""
        n, d = matrix.shape
        k = min(k, n)
        rng = np.random.RandomState(42)
        # K-means++ init
        centroids = [matrix[rng.randint(n)]]
        for _ in range(k - 1):
            dists = np.array([min(np.linalg.norm(x - c) ** 2 for c in centroids) for x in matrix])
            probs = dists / dists.sum()
            centroids.append(matrix[rng.choice(n, p=probs)])
        C = np.array(centroids, dtype=np.float32)

        for _ in range(self.max_iter):
            # Assignment
            dists = np.linalg.norm(matrix[:, None, :] - C[None, :, :], axis=2)  # (n, k)
            labels = np.argmin(dists, axis=1)
            # Update
            new_C = np.zeros_like(C)
            counts = np.zeros(k, dtype=np.int32)
            for i, lab in enumerate(labels):
                new_C[lab] += matrix[i]
                counts[lab] += 1
            for j in range(k):
                if counts[j] > 0:
                    new_C[j] /= counts[j]
                else:
                    new_C[j] = matrix[rng.randint(n)]
            if np.allclose(C, new_C, atol=1e-4):
                break
            C = new_C
        return C

    def _rebuild_clusters(self) -> None:
        ids    = list(self._id_to_vec.keys())
        matrix = np.array([self._id_to_vec[i] for i in ids], dtype=np.float32)
        if len(matrix) == 0:
            return
        k = min(self.n_clusters, len(matrix))
        self._centroids = self._kmeans(matrix, k)
        self._clusters  = defaultdict(list)
        for id_, vec in self._id_to_vec.items():
            clu = int(np.argmin(np.linalg.norm(self._centroids - vec, axis=1)))
            self._clusters[clu].append(id_)
            self._id_to_clu[id_] = clu
        self._dirty = False

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def add(self, id_: str, vector: np.ndarray) -> None:
        with self._lock:
            self._id_to_vec[id_] = vector.astype(np.float32)
            self._dirty = True

    def delete(self, id_: str) -> None:
        with self._lock:
            if id_ not in self._id_to_vec:
                return
            clu = self._id_to_clu.pop(id_, None)
            if clu is not None and clu in self._clusters:
                try:
                    self._clusters[clu].remove(id_)
                except ValueError:
                    pass
            del self._id_to_vec[id_]
            self._dirty = True

    def search(self, query: np.ndarray, k: int) -> List[Tuple[float, str]]:
        with self._lock:
            if not self._id_to_vec:
                return []
            if self._dirty or self._centroids is None:
                self._rebuild_clusters()

            q = query.astype(np.float32)
            # Find closest clusters
            centroid_dists = np.linalg.norm(self._centroids - q, axis=1)
            probe_clusters = np.argsort(centroid_dists)[: self.n_probe]

            candidates = []
            for clu in probe_clusters:
                for id_ in self._clusters.get(int(clu), []):
                    vec = self._id_to_vec[id_]
                    d   = cosine_distance(q, vec)
                    candidates.append((d, id_))

            candidates.sort()
            return candidates[:k]

    def rebuild(self, ids: List[str], matrix: np.ndarray) -> None:
        with self._lock:
            self._id_to_vec = {id_: matrix[i].astype(np.float32) for i, id_ in enumerate(ids)}
            self._dirty     = True

    def __len__(self) -> int:
        return len(self._id_to_vec)


# ---------------------------------------------------------------------------
# Index Router
# ---------------------------------------------------------------------------

class IndexRouter:
    """
    Manages one or more index instances per collection partition and routes
    ``add`` / ``search`` / ``delete`` calls to the appropriate index.

    Partition keys come from ``dynamic_index_params`` (e.g. domain,
    article_type).  Each unique (index_type, partition_key) pair gets its
    own index instance.

    For most users there will be a single "default" partition.
    """

    def __init__(self) -> None:
        self._indices: Dict[str, BaseIndex] = {}   # partition_key → index
        self._id_to_partition: Dict[str, str] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    #  Index type selection
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_index_type(
        dynamic_params: Optional[Dict[str, Any]],
        n_items: int,
    ) -> str:
        if dynamic_params is None:
            dynamic_params = {}

        explicit = dynamic_params.get("index_type")
        if explicit in (INDEX_FLAT, INDEX_HNSW, INDEX_IVF):
            return explicit

        art_type    = dynamic_params.get("article_type", "default")
        art_default = ARTICLE_TYPE_DEFAULTS.get(art_type, ARTICLE_TYPE_DEFAULTS["default"])
        preferred   = art_default.get("index_type", INDEX_HNSW)

        # Auto-switch small collections to flat for exact recall
        if n_items < AUTO_INDEX_THRESHOLD and preferred != INDEX_IVF:
            return INDEX_FLAT

        return preferred

    @staticmethod
    def _make_index(index_type: str, params: Optional[Dict[str, Any]] = None) -> BaseIndex:
        if params is None:
            params = {}
        if index_type == INDEX_IVF:
            return IVFIndex(
                n_clusters=params.get("ivf_n_clusters", IVF_DEFAULT_N_CLUSTERS),
                n_probe=params.get("ivf_n_probe", IVF_DEFAULT_N_PROBE),
            )
        if index_type == INDEX_HNSW:
            return HNSWIndex(
                M=params.get("hnsw_M", 16),
                ef_construction=params.get("hnsw_ef_construction", 200),
                ef_search=params.get("hnsw_ef_search", 50),
            )
        return FlatIndex()

    # ------------------------------------------------------------------
    #  Partition management
    # ------------------------------------------------------------------

    @staticmethod
    def _partition_key(dynamic_params: Optional[Dict[str, Any]]) -> str:
        if not dynamic_params:
            return "default"
        parts = []
        for field in ("article_type", "domain", "evidence_level"):
            val = dynamic_params.get(field)
            if val:
                parts.append(f"{field}:{val}")
        return "|".join(parts) or "default"

    def _get_or_create_index(
        self,
        partition_key: str,
        dynamic_params: Optional[Dict[str, Any]],
        n_items_hint: int = 0,
    ) -> BaseIndex:
        if partition_key not in self._indices:
            itype = self._resolve_index_type(dynamic_params, n_items_hint)
            self._indices[partition_key] = self._make_index(itype, dynamic_params)
        return self._indices[partition_key]

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def add(
        self,
        id_: str,
        vector: np.ndarray,
        dynamic_params: Optional[Dict[str, Any]] = None,
        n_items_hint: int = 0,
    ) -> None:
        with self._lock:
            pk = self._partition_key(dynamic_params)
            # Auto-upgrade flat → hnsw when threshold crossed
            if pk in self._indices:
                idx = self._indices[pk]
                if isinstance(idx, FlatIndex) and len(idx) >= AUTO_INDEX_THRESHOLD:
                    # Migrate to HNSW
                    new_idx = HNSWIndex()
                    ids_list = list(idx._ids)
                    for mid, mvec in zip(ids_list, idx._matrix):
                        new_idx.add(mid, mvec)
                    self._indices[pk] = new_idx
                    idx = new_idx

            idx = self._get_or_create_index(pk, dynamic_params, n_items_hint)
            idx.add(id_, vector)
            self._id_to_partition[id_] = pk

    def delete(self, id_: str) -> None:
        with self._lock:
            pk = self._id_to_partition.pop(id_, None)
            if pk and pk in self._indices:
                self._indices[pk].delete(id_)

    def search(
        self,
        query: np.ndarray,
        k: int,
        dynamic_params: Optional[Dict[str, Any]] = None,
        candidate_ids: Optional[List[str]] = None,
    ) -> List[Tuple[float, str]]:
        """
        Search across all partitions (or a specific one if dynamic_params
        maps to a known partition).  Merge and return top-k.
        """
        with self._lock:
            pk = self._partition_key(dynamic_params)

            # Try targeted partition first
            target_indices: List[BaseIndex] = []
            if pk in self._indices:
                target_indices = [self._indices[pk]]
            else:
                target_indices = list(self._indices.values())

            if not target_indices:
                return []

            all_results: List[Tuple[float, str]] = []
            for idx in target_indices:
                results = idx.search(query, k)
                all_results.extend(results)

            # If candidate_ids restriction, filter
            if candidate_ids is not None:
                cid_set = set(candidate_ids)
                all_results = [(d, i) for d, i in all_results if i in cid_set]

            all_results.sort()
            return all_results[:k]

    def rebuild_from_storage(
        self,
        ids: List[str],
        matrix: np.ndarray,
        routing_metas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Re-populate all indices from stored vectors (called on collection load).
        """
        with self._lock:
            self._indices         = {}
            self._id_to_partition = {}

        for i, id_ in enumerate(ids):
            dynamic_params = routing_metas[i] if routing_metas else None
            self.add(id_, matrix[i], dynamic_params=dynamic_params)

    def total_items(self) -> int:
        return len(self._id_to_partition)
