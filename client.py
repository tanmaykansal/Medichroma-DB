"""
medchroma/client.py
-------------------
ChromaDB-compatible client classes.

Exposed classes
---------------
  Client              – in-memory + persisted (default)
  EphemeralClient     – never writes to disk
  PersistentClient    – always writes to disk at a specified path

All three expose the same API:
  create_collection, get_collection, get_or_create_collection,
  list_collections, delete_collection, reset, heartbeat.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from medchroma.collection import Collection
from medchroma.config import (
    CollectionConfig,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_PERSIST_DIR,
    MedChromaSettings,
)
from medchroma.embedding import BaseEmbeddingFunction, get_default_embedding_function
from medchroma.storage import StorageBackend, StorageRegistry


# ---------------------------------------------------------------------------
# Collection registry file (persists collection metadata across restarts)
# ---------------------------------------------------------------------------

_REGISTRY_FILE = "collections.json"


def _load_registry(persist_dir: str) -> Dict[str, Dict]:
    path = os.path.join(persist_dir, _REGISTRY_FILE)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_registry(persist_dir: str, registry: Dict[str, Dict]) -> None:
    os.makedirs(persist_dir, exist_ok=True)
    path = os.path.join(persist_dir, _REGISTRY_FILE)
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)


# ---------------------------------------------------------------------------
# Base client implementation
# ---------------------------------------------------------------------------

class _BaseClient:
    """
    Internal implementation shared by Client, EphemeralClient, PersistentClient.
    """

    def __init__(
        self,
        persist_directory: str,
        settings:          Optional[MedChromaSettings] = None,
        ephemeral:         bool                        = False,
    ) -> None:
        self._persist_dir = persist_directory
        self._ephemeral   = ephemeral
        self._settings    = settings or MedChromaSettings(persist_directory=persist_directory)
        self._lock        = threading.RLock()

        # Collection registry: name → {metadata, embedding_dim}
        if not ephemeral:
            self._registry = _load_registry(persist_directory)
        else:
            self._registry: Dict[str, Dict] = {}

        self._storage_registry = StorageRegistry(persist_directory)
        # In-memory collection objects cache
        self._collections: Dict[str, Collection] = {}

    # ------------------------------------------------------------------
    #  create_collection()
    # ------------------------------------------------------------------

    def create_collection(
        self,
        name:               str,
        metadata:           Optional[Dict[str, Any]]     = None,
        embedding_function: Optional[BaseEmbeddingFunction] = None,
        get_or_create:      bool                         = False,
    ) -> Collection:
        """
        Create a new collection.

        Parameters
        ----------
        name :               Collection name (unique within this client)
        metadata :           Collection-level metadata dict
        embedding_function : Optional custom embedding function
        get_or_create :      If True, return existing collection instead of raising

        Returns
        -------
        Collection

        Raises
        ------
        ValueError if the collection already exists and get_or_create is False.
        """
        with self._lock:
            if name in self._registry:
                if get_or_create:
                    return self._load_collection(name, embedding_function)
                raise ValueError(
                    f"Collection {name!r} already exists. "
                    "Use get_or_create_collection() or delete it first."
                )

            # Determine embedding dim
            if embedding_function is not None:
                dim = getattr(embedding_function, "dim", DEFAULT_EMBEDDING_DIM)
            else:
                dim = self._settings.default_embedding_dim

            cfg = CollectionConfig(
                name=name,
                embedding_dim=dim,
                persist_dir=self._persist_dir,
                metadata=metadata or {},
            )

            # Register
            self._registry[name] = {
                "metadata":      metadata or {},
                "embedding_dim": dim,
            }
            if not self._ephemeral:
                _save_registry(self._persist_dir, self._registry)

            # Build storage backend
            backend = self._storage_registry.get_or_create(name, dim)

            # Build collection object
            coll = Collection(
                name=name,
                config=cfg,
                storage_backend=backend,
                embedding_function=embedding_function,
                metadata=metadata,
            )
            self._collections[name] = coll
            return coll

    # ------------------------------------------------------------------
    #  get_collection()
    # ------------------------------------------------------------------

    def get_collection(
        self,
        name:               str,
        embedding_function: Optional[BaseEmbeddingFunction] = None,
    ) -> Collection:
        """
        Retrieve an existing collection by name.

        Raises
        ------
        ValueError if the collection does not exist.
        """
        with self._lock:
            if name not in self._registry:
                raise ValueError(
                    f"Collection {name!r} does not exist. "
                    "Use create_collection() to create it."
                )
            return self._load_collection(name, embedding_function)

    # ------------------------------------------------------------------
    #  get_or_create_collection()
    # ------------------------------------------------------------------

    def get_or_create_collection(
        self,
        name:               str,
        metadata:           Optional[Dict[str, Any]]     = None,
        embedding_function: Optional[BaseEmbeddingFunction] = None,
    ) -> Collection:
        """
        Return an existing collection or create it if it does not exist.
        """
        return self.create_collection(
            name=name,
            metadata=metadata,
            embedding_function=embedding_function,
            get_or_create=True,
        )

    # ------------------------------------------------------------------
    #  list_collections()
    # ------------------------------------------------------------------

    def list_collections(self) -> List[Collection]:
        """
        Return all collections as a list of Collection objects.
        """
        with self._lock:
            return [
                self._load_collection(name)
                for name in list(self._registry.keys())
            ]

    # ------------------------------------------------------------------
    #  delete_collection()
    # ------------------------------------------------------------------

    def delete_collection(self, name: str) -> None:
        """
        Permanently delete a collection and all its data.

        Raises
        ------
        ValueError if the collection does not exist.
        """
        with self._lock:
            if name not in self._registry:
                raise ValueError(f"Collection {name!r} does not exist.")

            # Remove in-memory cache
            self._collections.pop(name, None)

            # Drop storage
            self._storage_registry.drop(name)

            # Remove from registry
            del self._registry[name]
            if not self._ephemeral:
                _save_registry(self._persist_dir, self._registry)

    # ------------------------------------------------------------------
    #  reset()
    # ------------------------------------------------------------------

    def reset(self) -> bool:
        """
        Delete ALL collections (if settings.allow_reset is True).

        Returns True on success.
        """
        if not self._settings.allow_reset:
            raise PermissionError(
                "reset() is disabled. Set allow_reset=True in MedChromaSettings."
            )
        with self._lock:
            for name in list(self._registry.keys()):
                try:
                    self.delete_collection(name)
                except Exception:
                    pass
            self._registry   = {}
            self._collections = {}
            if not self._ephemeral:
                _save_registry(self._persist_dir, self._registry)
        return True

    # ------------------------------------------------------------------
    #  heartbeat()
    # ------------------------------------------------------------------

    def heartbeat(self) -> int:
        """Return a nanosecond-precision heartbeat (Chroma compat)."""
        return time.time_ns()

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    def _load_collection(
        self,
        name:               str,
        embedding_function: Optional[BaseEmbeddingFunction] = None,
    ) -> Collection:
        """Return cached Collection or rebuild from storage."""
        if name in self._collections:
            coll = self._collections[name]
            # Optionally override embedding function
            if embedding_function is not None:
                coll._emb_fn = embedding_function
            return coll

        reg_entry = self._registry.get(name, {})
        dim       = reg_entry.get("embedding_dim", DEFAULT_EMBEDDING_DIM)
        meta      = reg_entry.get("metadata", {})

        cfg = CollectionConfig(
            name=name,
            embedding_dim=dim,
            persist_dir=self._persist_dir,
            metadata=meta,
        )
        backend = self._storage_registry.get_or_create(name, dim)
        coll    = Collection(
            name=name,
            config=cfg,
            storage_backend=backend,
            embedding_function=embedding_function,
            metadata=meta,
        )
        self._collections[name] = coll
        return coll

    # ------------------------------------------------------------------
    #  Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        mode = "ephemeral" if self._ephemeral else f"persist={self._persist_dir!r}"
        return f"{self.__class__.__name__}({mode}, collections={len(self._registry)})"


# ---------------------------------------------------------------------------
# Public client classes (mirror ChromaDB's factory pattern)
# ---------------------------------------------------------------------------

class Client(_BaseClient):
    """
    Default MedChroma client.

    Persists data to ``persist_directory`` (default: ``.medchroma_data``).
    Equivalent to ChromaDB's ``chromadb.Client()`` / ``PersistentClient()``.

    Usage
    -----
    >>> import medchroma
    >>> client = medchroma.Client()
    >>> col = client.create_collection("papers")
    """

    def __init__(
        self,
        persist_directory: str                        = DEFAULT_PERSIST_DIR,
        settings:          Optional[MedChromaSettings] = None,
    ) -> None:
        super().__init__(
            persist_directory=persist_directory,
            settings=settings,
            ephemeral=False,
        )


class EphemeralClient(_BaseClient):
    """
    In-memory-only client (no disk writes).

    Equivalent to ChromaDB's ``chromadb.EphemeralClient()``.

    Usage
    -----
    >>> client = medchroma.EphemeralClient()
    """

    def __init__(
        self,
        settings: Optional[MedChromaSettings] = None,
    ) -> None:
        super().__init__(
            persist_directory=":memory:",
            settings=settings,
            ephemeral=True,
        )


class PersistentClient(_BaseClient):
    """
    Client that always writes to a specified on-disk path.

    Equivalent to ChromaDB's ``chromadb.PersistentClient(path=...)``.

    Usage
    -----
    >>> client = medchroma.PersistentClient(path="/data/my_db")
    """

    def __init__(
        self,
        path:     str                        = DEFAULT_PERSIST_DIR,
        settings: Optional[MedChromaSettings] = None,
    ) -> None:
        super().__init__(
            persist_directory=path,
            settings=settings,
            ephemeral=False,
        )


# ---------------------------------------------------------------------------
# Module-level convenience factory (mirrors chromadb.Client())
# ---------------------------------------------------------------------------

def _make_client(
    persist_directory: Optional[str] = None,
    settings:          Optional[MedChromaSettings] = None,
) -> Client:
    """Internal factory used by medchroma.__init__."""
    return Client(
        persist_directory=persist_directory or DEFAULT_PERSIST_DIR,
        settings=settings,
    )
