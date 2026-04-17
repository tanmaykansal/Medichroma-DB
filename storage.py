"""
medchroma/storage.py
--------------------
Persistent storage backend for MedChroma.

Architecture
------------
  SQLiteMetadataStore  – metadata, documents, routing info (SQLite3)
  VectorStore          – float32 vectors + id index (numpy + pickle)
  StorageBackend       – facade combining both; one instance per collection

All public methods are thread-safe via a single RWLock-style mutex.
"""

from __future__ import annotations

import json
import os
import pickle
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# SQLite metadata store
# ---------------------------------------------------------------------------

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    document        TEXT,
    metadata        TEXT NOT NULL DEFAULT '{}',
    routing_meta    TEXT NOT NULL DEFAULT '{}',
    embedding_dim   INTEGER,
    version         INTEGER NOT NULL DEFAULT 1,
    created_at      REAL,
    updated_at      REAL
);
"""

_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_created_at ON documents(created_at);
"""


def _now() -> float:
    import time
    return time.time()


class SQLiteMetadataStore:
    """
    Stores document text and metadata in a SQLite3 database.

    Metadata and routing_meta are stored as JSON blobs.
    """

    def __init__(self, db_path: str) -> None:
        self._path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._local = threading.local()
        # Initialise schema
        with self._conn() as conn:
            conn.execute(_CREATE_TABLE)
            conn.execute(_CREATE_INDEX)
            conn.commit()

    # ------------------------------------------------------------------ #
    #  Connection management (per-thread)                                  #
    # ------------------------------------------------------------------ #

    def _conn(self) -> sqlite3.Connection:
        if not getattr(self._local, "conn", None):
            conn = sqlite3.connect(self._path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            self._local.conn = conn
        return self._local.conn

    # ------------------------------------------------------------------ #
    #  CRUD                                                                 #
    # ------------------------------------------------------------------ #

    def upsert(
        self,
        id: str,
        document: Optional[str],
        metadata: Dict[str, Any],
        routing_meta: Dict[str, Any],
        embedding_dim: int,
    ) -> None:
        ts = _now()
        conn = self._conn()
        conn.execute(
            """
            INSERT INTO documents
                (id, document, metadata, routing_meta, embedding_dim, version, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                document      = excluded.document,
                metadata      = excluded.metadata,
                routing_meta  = excluded.routing_meta,
                embedding_dim = excluded.embedding_dim,
                version       = documents.version + 1,
                updated_at    = excluded.updated_at
            """,
            (
                id,
                document,
                json.dumps(metadata),
                json.dumps(routing_meta),
                embedding_dim,
                ts,
                ts,
            ),
        )
        conn.commit()

    def upsert_batch(
        self,
        ids: List[str],
        documents: List[Optional[str]],
        metadatas: List[Dict[str, Any]],
        routing_metas: List[Dict[str, Any]],
        embedding_dim: int,
    ) -> None:
        ts = _now()
        conn = self._conn()
        rows = [
            (
                ids[i],
                documents[i] if documents else None,
                json.dumps(metadatas[i] if metadatas else {}),
                json.dumps(routing_metas[i] if routing_metas else {}),
                embedding_dim,
                1,
                ts,
                ts,
            )
            for i in range(len(ids))
        ]
        conn.executemany(
            """
            INSERT INTO documents
                (id, document, metadata, routing_meta, embedding_dim, version, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                document      = excluded.document,
                metadata      = excluded.metadata,
                routing_meta  = excluded.routing_meta,
                embedding_dim = excluded.embedding_dim,
                version       = documents.version + 1,
                updated_at    = excluded.updated_at
            """,
            rows,
        )
        conn.commit()

    def get_by_id(self, id: str) -> Optional[Dict[str, Any]]:
        row = self._conn().execute(
            "SELECT * FROM documents WHERE id = ?", (id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_by_ids(self, ids: List[str]) -> List[Optional[Dict[str, Any]]]:
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self._conn().execute(
            f"SELECT * FROM documents WHERE id IN ({placeholders})", ids
        ).fetchall()
        by_id = {r["id"]: self._row_to_dict(r) for r in rows}
        return [by_id.get(i) for i in ids]

    def get_all(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM documents ORDER BY created_at"
        params: list = []
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = [limit, offset]
        rows = self._conn().execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_all_ids(self) -> List[str]:
        rows = self._conn().execute("SELECT id FROM documents ORDER BY created_at").fetchall()
        return [r["id"] for r in rows]

    def delete(self, id: str) -> None:
        conn = self._conn()
        conn.execute("DELETE FROM documents WHERE id = ?", (id,))
        conn.commit()

    def delete_batch(self, ids: List[str]) -> None:
        if not ids:
            return
        conn = self._conn()
        placeholders = ",".join("?" * len(ids))
        conn.execute(f"DELETE FROM documents WHERE id IN ({placeholders})", ids)
        conn.commit()

    def count(self) -> int:
        row = self._conn().execute("SELECT COUNT(*) FROM documents").fetchone()
        return row[0]

    def drop_all(self) -> None:
        conn = self._conn()
        conn.execute("DELETE FROM documents")
        conn.commit()

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["metadata"]     = json.loads(d.get("metadata") or "{}")
        d["routing_meta"] = json.loads(d.get("routing_meta") or "{}")
        return d


# ---------------------------------------------------------------------------
# Vector store (numpy array + id list)
# ---------------------------------------------------------------------------

class VectorStore:
    """
    In-memory numpy vector store with optional on-disk persistence.

    Maintains a (N, D) float32 matrix and a parallel list of id strings.
    Snapshots are saved as .npy + .pkl pairs.

    Thread-safety: callers must hold the parent StorageBackend lock.
    """

    def __init__(self, dim: int, vectors_path: str, ids_path: str) -> None:
        self._dim         = dim
        self._vectors_path = vectors_path
        self._ids_path     = ids_path
        self._vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._ids: List[str]       = []
        self._id_to_idx: Dict[str, int] = {}
        self._load()

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _load(self) -> None:
        if os.path.exists(self._vectors_path) and os.path.exists(self._ids_path):
            try:
                self._vectors = np.load(self._vectors_path)
                with open(self._ids_path, "rb") as f:
                    self._ids = pickle.load(f)
                self._id_to_idx = {id_: i for i, id_ in enumerate(self._ids)}
                # Dimension mismatch guard
                if self._vectors.shape[1] != self._dim:
                    self._vectors = np.empty((0, self._dim), dtype=np.float32)
                    self._ids = []
                    self._id_to_idx = {}
            except Exception:
                self._vectors    = np.empty((0, self._dim), dtype=np.float32)
                self._ids        = []
                self._id_to_idx  = {}

    def save(self) -> None:
        os.makedirs(os.path.dirname(self._vectors_path) or ".", exist_ok=True)
        np.save(self._vectors_path, self._vectors)
        with open(self._ids_path, "wb") as f:
            pickle.dump(self._ids, f)

    # ------------------------------------------------------------------ #
    #  Mutation                                                            #
    # ------------------------------------------------------------------ #

    def add(self, id_: str, vector: np.ndarray) -> None:
        vec = vector.astype(np.float32).reshape(1, -1)
        if id_ in self._id_to_idx:
            # Update in place
            self._vectors[self._id_to_idx[id_]] = vec
        else:
            self._id_to_idx[id_] = len(self._ids)
            self._ids.append(id_)
            self._vectors = np.vstack([self._vectors, vec]) if len(self._vectors) else vec

    def add_batch(self, ids: List[str], vectors: np.ndarray) -> None:
        for id_, vec in zip(ids, vectors):
            self.add(id_, vec)

    def delete(self, id_: str) -> None:
        if id_ not in self._id_to_idx:
            return
        idx = self._id_to_idx.pop(id_)
        self._ids.pop(idx)
        self._vectors = np.delete(self._vectors, idx, axis=0)
        # Rebuild index map (only entries after deleted index shift by -1)
        for id_key, i in self._id_to_idx.items():
            if i > idx:
                self._id_to_idx[id_key] = i - 1

    def delete_batch(self, ids: List[str]) -> None:
        # Sort indices descending to avoid re-index issues
        idxs = sorted(
            (self._id_to_idx[i] for i in ids if i in self._id_to_idx),
            reverse=True,
        )
        for id_ in ids:
            self._id_to_idx.pop(id_, None)
            if id_ in self._ids:
                self._ids.remove(id_)
        if idxs:
            self._vectors = np.delete(self._vectors, idxs, axis=0)
        # Rebuild full index map (simpler than incremental for batches)
        self._id_to_idx = {id_: i for i, id_ in enumerate(self._ids)}

    def drop_all(self) -> None:
        self._vectors   = np.empty((0, self._dim), dtype=np.float32)
        self._ids       = []
        self._id_to_idx = {}

    # ------------------------------------------------------------------ #
    #  Queries                                                             #
    # ------------------------------------------------------------------ #

    def get_vector(self, id_: str) -> Optional[np.ndarray]:
        idx = self._id_to_idx.get(id_)
        return None if idx is None else self._vectors[idx].copy()

    def get_vectors(self, ids: List[str]) -> List[Optional[np.ndarray]]:
        return [self.get_vector(i) for i in ids]

    def get_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """Return a copy of the full (N, D) matrix and corresponding ids."""
        return self._vectors.copy(), list(self._ids)

    def get_subset_matrix(self, ids: List[str]) -> Tuple[np.ndarray, List[str]]:
        valid = [(i, self._id_to_idx[i]) for i in ids if i in self._id_to_idx]
        if not valid:
            return np.empty((0, self._dim), dtype=np.float32), []
        id_list, idx_list = zip(*valid)
        return self._vectors[list(idx_list)].copy(), list(id_list)

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def all_ids(self) -> List[str]:
        return list(self._ids)


# ---------------------------------------------------------------------------
# Combined storage backend
# ---------------------------------------------------------------------------

class StorageBackend:
    """
    High-level facade: combines SQLiteMetadataStore + VectorStore.

    One instance is created per collection.
    Thread-safety: a single reentrant lock wraps all mutation operations.
    """

    def __init__(
        self,
        collection_name: str,
        persist_dir: str,
        embedding_dim: int,
    ) -> None:
        safe_name = _safe_dirname(collection_name)
        coll_dir  = os.path.join(persist_dir, safe_name)
        os.makedirs(coll_dir, exist_ok=True)

        db_path      = os.path.join(coll_dir, "metadata.db")
        vectors_path = os.path.join(coll_dir, "vectors.npy")
        ids_path     = os.path.join(coll_dir, "ids.pkl")

        self._meta   = SQLiteMetadataStore(db_path)
        self._vstore = VectorStore(embedding_dim, vectors_path, ids_path)
        self._lock   = threading.RLock()
        self._dim    = embedding_dim

    # ------------------------------------------------------------------ #
    #  Writes                                                              #
    # ------------------------------------------------------------------ #

    def upsert(
        self,
        id_: str,
        vector: np.ndarray,
        document: Optional[str],
        metadata: Dict[str, Any],
        routing_meta: Dict[str, Any],
    ) -> None:
        with self._lock:
            self._meta.upsert(id_, document, metadata, routing_meta, self._dim)
            self._vstore.add(id_, vector)
            self._vstore.save()

    def upsert_batch(
        self,
        ids: List[str],
        vectors: np.ndarray,
        documents: List[Optional[str]],
        metadatas: List[Dict[str, Any]],
        routing_metas: List[Dict[str, Any]],
    ) -> None:
        with self._lock:
            self._meta.upsert_batch(ids, documents, metadatas, routing_metas, self._dim)
            self._vstore.add_batch(ids, vectors)
            self._vstore.save()

    def delete(self, ids: List[str]) -> None:
        with self._lock:
            self._meta.delete_batch(ids)
            self._vstore.delete_batch(ids)
            self._vstore.save()

    def drop_all(self) -> None:
        with self._lock:
            self._meta.drop_all()
            self._vstore.drop_all()
            self._vstore.save()

    # ------------------------------------------------------------------ #
    #  Reads                                                               #
    # ------------------------------------------------------------------ #

    def get_record(self, id_: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._meta.get_by_id(id_)
            if rec:
                rec["embedding"] = self._vstore.get_vector(id_)
            return rec

    def get_records(self, ids: List[str]) -> List[Optional[Dict[str, Any]]]:
        with self._lock:
            recs = self._meta.get_by_ids(ids)
            for rec in recs:
                if rec:
                    rec["embedding"] = self._vstore.get_vector(rec["id"])
            return recs

    def get_all_records(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            recs = self._meta.get_all(limit=limit, offset=offset)
            for rec in recs:
                rec["embedding"] = self._vstore.get_vector(rec["id"])
            return recs

    def get_all_ids(self) -> List[str]:
        with self._lock:
            return self._meta.get_all_ids()

    def get_vector_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """Return (matrix, ids) for all stored vectors."""
        with self._lock:
            return self._vstore.get_matrix()

    def get_subset_matrix(self, ids: List[str]) -> Tuple[np.ndarray, List[str]]:
        with self._lock:
            return self._vstore.get_subset_matrix(ids)

    def count(self) -> int:
        with self._lock:
            return self._meta.count()

    @property
    def dim(self) -> int:
        return self._dim

    def all_ids(self) -> List[str]:
        with self._lock:
            return self._vstore.all_ids


# ---------------------------------------------------------------------------
# Collection-level registry (one StorageBackend per collection)
# ---------------------------------------------------------------------------

class StorageRegistry:
    """
    Manages StorageBackend instances (one per collection) within a persist dir.
    """

    def __init__(self, persist_dir: str) -> None:
        self._persist_dir = persist_dir
        self._backends: Dict[str, StorageBackend] = {}
        self._lock = threading.Lock()

    def get_or_create(
        self, name: str, embedding_dim: int
    ) -> StorageBackend:
        with self._lock:
            if name not in self._backends:
                self._backends[name] = StorageBackend(
                    name, self._persist_dir, embedding_dim
                )
            return self._backends[name]

    def drop(self, name: str) -> None:
        with self._lock:
            backend = self._backends.pop(name, None)
            if backend:
                backend.drop_all()

    def list_names(self) -> List[str]:
        """Names inferred from sub-directories."""
        base = Path(self._persist_dir)
        if not base.exists():
            return list(self._backends.keys())
        dirs = {d.name for d in base.iterdir() if d.is_dir()}
        known = set(self._backends.keys())
        return sorted(dirs | known)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_dirname(name: str) -> str:
    """Convert collection name to a filesystem-safe directory name."""
    import re
    return re.sub(r"[^\w\-]", "_", name)
