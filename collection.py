"""
medchroma/collection.py
-----------------------
ChromaDB-compatible Collection class.

All public method signatures and return types are identical to ChromaDB's
``Collection`` object.  The implementation routes through the custom
engine: EmbeddingRouter → StorageBackend → IndexRouter → RetrievalPipeline.

Extension parameters
--------------------
  Collection.add()   accepts ``dynamic_index_params``   (dict, optional)
  Collection.query() accepts ``dynamic_retrieval_params`` (dict, optional)

These do not break the existing signature — they are keyword-only with
default=None.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from medchroma.config import (
    ARTICLE_TYPE_DEFAULTS,
    CITATION_DENSITY_CHUNK_MULT,
    CollectionConfig,
)
from medchroma.embedding import BaseEmbeddingFunction, EmbeddingRouter
from medchroma.index_engine import IndexRouter
from medchroma.retrieval import CitationGraph, RetrievalPipeline
from medchroma.storage import StorageBackend
from medchroma.utils import (
    adaptive_chunk,
    lengths_match,
    validate_documents,
    validate_embeddings,
    validate_ids,
    validate_metadatas,
)


# Chroma include defaults
_DEFAULT_QUERY_INCLUDE = ["metadatas", "documents", "distances"]
_DEFAULT_GET_INCLUDE   = ["metadatas", "documents"]


class Collection:
    """
    A named collection of vectors with full ChromaDB-compatible API.

    Parameters
    ----------
    name :               Collection name
    config :             CollectionConfig (dim, index type, persist dir…)
    storage_backend :    StorageBackend instance (created by Client)
    embedding_function : Optional callable; if None, TF-IDF is used.
    metadata :           Arbitrary collection-level metadata dict
    """

    def __init__(
        self,
        name: str,
        config: CollectionConfig,
        storage_backend: StorageBackend,
        embedding_function: Optional[BaseEmbeddingFunction] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name     = name
        self.metadata = metadata or {}
        self._config  = config
        self._storage = storage_backend
        self._emb_fn  = embedding_function
        self._emb_router = EmbeddingRouter(default_dim=config.embedding_dim)
        self._index   = IndexRouter()
        self._citation_graph = CitationGraph()
        self._pipeline = RetrievalPipeline(citation_graph=self._citation_graph)
        self._lock    = threading.RLock()
        self._bootstrapped = False

        # Restore index from persisted vectors
        self._bootstrap_index()

    # ------------------------------------------------------------------
    #  Bootstrap
    # ------------------------------------------------------------------

    def _bootstrap_index(self) -> None:
        """Re-populate the IndexRouter from storage on first access."""
        with self._lock:
            if self._bootstrapped:
                return
            matrix, ids = self._storage.get_vector_matrix()
            if len(ids) > 0:
                all_recs = self._storage.get_all_records()
                routing_metas = [r.get("routing_meta") or {} for r in all_recs]
                self._index.rebuild_from_storage(ids, matrix, routing_metas)
                # Restore citation graph
                for rec in all_recs:
                    rm = rec.get("routing_meta") or {}
                    if rm.get("cites") or rm.get("cited_by"):
                        self._citation_graph.update(rec["id"], rm)
            self._bootstrapped = True

    # ------------------------------------------------------------------
    #  Embedding helpers
    # ------------------------------------------------------------------

    def _get_embedding_fn(
        self, dynamic_index_params: Optional[Dict[str, Any]] = None
    ) -> BaseEmbeddingFunction:
        if self._emb_fn is not None:
            return self._emb_fn
        return self._emb_router.get(dynamic_index_params)

    def _embed_texts(
        self,
        texts: List[Optional[str]],
        dynamic_index_params: Optional[Dict[str, Any]] = None,
    ) -> List[np.ndarray]:
        fn    = self._get_embedding_fn(dynamic_index_params)
        valid = [t if t else "" for t in texts]
        raw   = fn(valid)
        return [np.asarray(v, dtype=np.float32) for v in raw]

    # ------------------------------------------------------------------
    #  Routing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_routing_meta(
        metadata: Optional[Dict[str, Any]],
        dynamic_index_params: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Merge metadata fields and dynamic_index_params into routing_meta
        for later use by the index router and retrieval pipeline.
        """
        routing: Dict[str, Any] = {}
        m = metadata or {}

        # Lift well-known fields from metadata
        for key in (
            "article_type", "evidence_level", "domain", "temporal_focus",
            "citation_density", "mesh_terms", "doi", "pmid", "journal_impact",
            "embedding_strategy", "chunking_mode", "year", "publication_year",
            "cites", "cited_by",
        ):
            if key in m:
                routing[key] = m[key]

        # dynamic_index_params take priority
        if dynamic_index_params:
            routing.update(dynamic_index_params)

        return routing

    @staticmethod
    def _resolve_chunk_params(
        routing_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Derive chunk_mode and chunk_size from routing meta."""
        art_type = routing_meta.get("article_type", "default")
        art_cfg  = ARTICLE_TYPE_DEFAULTS.get(art_type, ARTICLE_TYPE_DEFAULTS["default"])

        chunk_mode = routing_meta.get("chunking_mode", art_cfg["chunk_mode"])
        chunk_size = int(routing_meta.get("chunk_size", art_cfg["chunk_size"]))

        # Adjust for citation density
        cit_density = routing_meta.get("citation_density", "moderate")
        mult        = CITATION_DENSITY_CHUNK_MULT.get(cit_density, 1.0)
        chunk_size  = max(64, int(chunk_size * mult))

        return {"chunk_mode": chunk_mode, "chunk_size": chunk_size}

    # ------------------------------------------------------------------
    #  add()
    # ------------------------------------------------------------------

    def add(
        self,
        ids:                  List[str],
        embeddings:           Optional[List] = None,
        metadatas:            Optional[List[Dict]] = None,
        documents:            Optional[List[str]]  = None,
        *,
        dynamic_index_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add items to the collection.

        Parameters
        ----------
        ids :                  List of unique string ids
        embeddings :           Pre-computed embeddings (optional)
        metadatas :            Per-item metadata dicts (optional)
        documents :            Text documents (optional, used for embedding if
                               ``embeddings`` is None)
        dynamic_index_params : MedChroma extension — controls chunking,
                               embedding strategy, and index routing.

        Raises
        ------
        ValueError if any ids already exist (use upsert for idempotent adds).
        """
        with self._lock:
            ids       = validate_ids(ids)
            metadatas = validate_metadatas(metadatas) or [{} for _ in ids]
            documents = validate_documents(documents)
            lengths_match(ids=ids, metadatas=metadatas,
                          **({} if documents is None else {"documents": documents}))

            n = len(ids)
            docs = documents or [None] * n

            # Build routing metas (one per item)
            routing_metas = [
                self._build_routing_meta(metadatas[i], dynamic_index_params)
                for i in range(n)
            ]

            # --- Embeddings ---
            if embeddings is not None:
                vecs = validate_embeddings(embeddings)
            else:
                # Possibly chunk long documents
                vecs = self._embed_with_chunking(docs, routing_metas, dynamic_index_params)

            assert vecs is not None
            lengths_match(ids=ids, vecs=vecs)

            dim = len(vecs[0])

            # --- Persist ---
            mat = np.stack(vecs, axis=0)
            self._storage.upsert_batch(ids, mat, docs, metadatas, routing_metas)

            # --- Index ---
            n_total = self._storage.count()
            for i, id_ in enumerate(ids):
                self._index.add(
                    id_, vecs[i],
                    dynamic_params=routing_metas[i],
                    n_items_hint=n_total,
                )

            # --- Citation graph ---
            for i, id_ in enumerate(ids):
                rm = routing_metas[i]
                if rm.get("cites") or rm.get("cited_by"):
                    self._citation_graph.update(id_, rm)

    # ------------------------------------------------------------------
    #  upsert()
    # ------------------------------------------------------------------

    def upsert(
        self,
        ids:                  List[str],
        embeddings:           Optional[List] = None,
        metadatas:            Optional[List[Dict]] = None,
        documents:            Optional[List[str]]  = None,
        *,
        dynamic_index_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Idempotent add-or-update (same signature as add)."""
        self.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
            dynamic_index_params=dynamic_index_params,
        )

    # ------------------------------------------------------------------
    #  update()
    # ------------------------------------------------------------------

    def update(
        self,
        ids:        List[str],
        embeddings: Optional[List] = None,
        metadatas:  Optional[List[Dict]] = None,
        documents:  Optional[List[str]]  = None,
    ) -> None:
        """
        Update existing items.  Raises KeyError for unknown ids.
        """
        with self._lock:
            ids = validate_ids(ids)
            for id_ in ids:
                if self._storage.get_record(id_) is None:
                    raise KeyError(f"id {id_!r} not found in collection {self.name!r}.")
            self.upsert(ids=ids, embeddings=embeddings,
                        metadatas=metadatas, documents=documents)

    # ------------------------------------------------------------------
    #  query()
    # ------------------------------------------------------------------

    def query(
        self,
        query_embeddings:          Optional[List]                = None,
        query_texts:               Optional[List[str]]           = None,
        n_results:                 int                           = 10,
        where:                     Optional[Dict[str, Any]]      = None,
        where_document:            Optional[Dict[str, Any]]      = None,
        include:                   List[str]                     = None,
        *,
        dynamic_retrieval_params:  Optional[Dict[str, Any]]      = None,
    ) -> Dict[str, Any]:
        """
        Query the collection for nearest neighbours.

        Parameters
        ----------
        query_embeddings :          Pre-computed query vectors
        query_texts :               Text queries (embedded automatically)
        n_results :                 Number of results per query
        where :                     Metadata filter
        where_document :            Document content filter
        include :                   Fields to return (metadatas, documents,
                                    distances, embeddings)
        dynamic_retrieval_params :  MedChroma extension — re-ranking controls.

        Returns
        -------
        dict with keys: ids, distances, documents, metadatas, embeddings
        Each value is a list-of-lists (one inner list per query).
        """
        if include is None:
            include = list(_DEFAULT_QUERY_INCLUDE)

        if query_embeddings is None and query_texts is None:
            raise ValueError("Either query_embeddings or query_texts must be provided.")

        with self._lock:
            self._bootstrap_index()

            # Embed query texts if needed
            if query_embeddings is not None:
                q_vecs = [np.asarray(e, dtype=np.float32) for e in query_embeddings]
            else:
                q_vecs = self._embed_texts(query_texts)

            # Fetch all records for filter + rerank
            all_records    = self._storage.get_all_records()
            records_by_id  = {r["id"]: r for r in all_records}

            # Wrap index search as a closure
            def _index_search(
                query_vec: np.ndarray,
                k: int,
                candidate_ids: Optional[List[str]],
            ) -> List:
                return self._index.search(
                    query_vec,
                    k=k,
                    dynamic_params=dynamic_retrieval_params,
                    candidate_ids=candidate_ids,
                )

            return self._pipeline.run(
                query_vectors=q_vecs,
                all_records=all_records,
                records_by_id=records_by_id,
                index_search_fn=_index_search,
                n_results=n_results,
                where=where,
                where_document=where_document,
                include=include,
                dynamic_retrieval_params=dynamic_retrieval_params,
            )

    # ------------------------------------------------------------------
    #  get()
    # ------------------------------------------------------------------

    def get(
        self,
        ids:            Optional[List[str]]      = None,
        where:          Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
        limit:          Optional[int]            = None,
        offset:         int                      = 0,
        include:        List[str]                = None,
    ) -> Dict[str, Any]:
        """
        Retrieve items by ids and/or filters.

        Returns a dict: {ids, embeddings, documents, metadatas}
        """
        if include is None:
            include = list(_DEFAULT_GET_INCLUDE)

        with self._lock:
            self._bootstrap_index()

            if ids is not None:
                ids = validate_ids(ids)
                records = [r for r in self._storage.get_records(ids) if r]
            else:
                records = self._storage.get_all_records(limit=limit, offset=offset)

            # Apply filters
            from medchroma.retrieval import MetadataFilter
            if where or where_document:
                passing_ids = set(MetadataFilter.filter(records, where, where_document))
                records     = [r for r in records if r["id"] in passing_ids]

            if limit is not None and ids is None:
                records = records[:limit]

            out_ids   = [r["id"] for r in records]
            out_docs  = [r.get("document") for r in records] if "documents" in include else None
            out_metas = [r.get("metadata") for r in records] if "metadatas" in include else None
            out_embs  = None
            if "embeddings" in include:
                out_embs = [
                    r["embedding"].tolist() if r.get("embedding") is not None else None
                    for r in records
                ]

            return {
                "ids":        out_ids,
                "embeddings": out_embs,
                "documents":  out_docs,
                "metadatas":  out_metas,
            }

    # ------------------------------------------------------------------
    #  delete()
    # ------------------------------------------------------------------

    def delete(
        self,
        ids:            Optional[List[str]]      = None,
        where:          Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Delete items by ids and/or filters.
        At least one of ids, where, or where_document must be provided.
        """
        if ids is None and where is None and where_document is None:
            raise ValueError("At least one of ids, where, or where_document must be provided.")

        with self._lock:
            if ids is not None:
                target_ids = validate_ids(ids)
            else:
                all_records = self._storage.get_all_records()
                from medchroma.retrieval import MetadataFilter
                target_ids = MetadataFilter.filter(all_records, where, where_document)

            if not target_ids:
                return

            # Remove from index
            for id_ in target_ids:
                self._index.delete(id_)

            # Remove from storage
            self._storage.delete(target_ids)

    # ------------------------------------------------------------------
    #  count()
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the number of items in the collection."""
        return self._storage.count()

    # ------------------------------------------------------------------
    #  peek()
    # ------------------------------------------------------------------

    def peek(self, limit: int = 10) -> Dict[str, Any]:
        """
        Return a preview of the first ``limit`` items.
        Same return format as get().
        """
        return self.get(
            limit=limit,
            include=["ids", "embeddings", "documents", "metadatas"],
        )

    # ------------------------------------------------------------------
    #  modify()  – collection-level metadata/name update
    # ------------------------------------------------------------------

    def modify(
        self,
        name:     Optional[str]             = None,
        metadata: Optional[Dict[str, Any]]  = None,
    ) -> None:
        """Update the collection name and/or metadata."""
        if name is not None:
            self.name = name
        if metadata is not None:
            self.metadata.update(metadata)

    # ------------------------------------------------------------------
    #  ChromaDB compat aliases (get_by_ids / update_by_ids / delete_by_ids)
    # ------------------------------------------------------------------

    def get_by_ids(self, ids: List[str]) -> Dict[str, Any]:
        """Alias for get(ids=ids)."""
        return self.get(ids=ids, include=["embeddings", "documents", "metadatas"])

    def update_by_ids(
        self,
        ids:        List[str],
        embeddings: Optional[List] = None,
        metadatas:  Optional[List[Dict]] = None,
        documents:  Optional[List[str]]  = None,
    ) -> None:
        """Alias for update()."""
        self.update(ids=ids, embeddings=embeddings,
                    metadatas=metadatas, documents=documents)

    def delete_by_ids(self, ids: List[str]) -> None:
        """Alias for delete(ids=ids)."""
        self.delete(ids=ids)

    # ------------------------------------------------------------------
    #  Internal: chunked embedding
    # ------------------------------------------------------------------

    def _embed_with_chunking(
        self,
        docs:                 List[Optional[str]],
        routing_metas:        List[Dict[str, Any]],
        dynamic_index_params: Optional[Dict[str, Any]],
    ) -> List[np.ndarray]:
        """
        For each document, apply adaptive chunking (when doc is long),
        embed all chunks, then return the mean-pooled chunk embedding as
        the document vector.
        """
        fn  = self._get_embedding_fn(dynamic_index_params)
        out = []

        for i, doc in enumerate(docs):
            if not doc:
                out.append(np.zeros(self._config.embedding_dim, dtype=np.float32))
                continue

            rm          = routing_metas[i]
            cp          = self._resolve_chunk_params(rm)
            chunks      = adaptive_chunk(
                doc,
                article_type=rm.get("article_type"),
                chunk_mode=cp["chunk_mode"],
                chunk_size=cp["chunk_size"],
            )

            raw         = fn(chunks)                                     # list of list[float]
            chunk_vecs  = np.array(raw, dtype=np.float32)                # (n_chunks, D)

            # Mean pooling over chunks
            mean_vec    = chunk_vecs.mean(axis=0)
            norm        = np.linalg.norm(mean_vec)
            doc_vec     = mean_vec / norm if norm > 0 else mean_vec
            out.append(doc_vec)

        return out

    # ------------------------------------------------------------------
    #  Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Collection(name={self.name!r}, "
            f"count={self.count()}, "
            f"dim={self._config.embedding_dim})"
        )
