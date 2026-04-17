"""
medchroma/retrieval.py
----------------------
Multi-stage retrieval pipeline.

Stages
------
1. MetadataFilter        – pre-filters by ``where`` / ``where_document``
2. IndexSearch           – approximate / exact vector search (via IndexRouter)
3. CitationEnricher      – optionally expands results via citation graph
4. MetadataWeightedReranker – final re-ranking using evidence level, recency, etc.

The pipeline is invoked by Collection.query().
``dynamic_retrieval_params`` can override any stage behaviour at query time.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from medchroma.config import EVIDENCE_LEVEL_WEIGHTS, TEMPORAL_FOCUS_RECENT_YEARS
from medchroma.utils import (
    evaluate_where_document_filter,
    evaluate_where_filter,
    recency_score,
    safe_float,
    safe_int,
)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

Record    = Dict[str, Any]     # a raw storage record
ResultRow = Dict[str, Any]     # enriched result with distance, score, etc.


# ---------------------------------------------------------------------------
# Stage 1: Metadata Filter
# ---------------------------------------------------------------------------

class MetadataFilter:
    """
    Applies ChromaDB-style ``where`` and ``where_document`` filters to a list
    of storage records.  Returns ids that pass both filters.
    """

    @staticmethod
    def filter(
        records: List[Record],
        where: Optional[Dict]           = None,
        where_document: Optional[Dict]  = None,
    ) -> List[str]:
        """Return a list of ids that satisfy both filter expressions."""
        if not where and not where_document:
            return [r["id"] for r in records]

        passing: List[str] = []
        for rec in records:
            meta     = rec.get("metadata") or {}
            document = rec.get("document") or ""

            if where and not evaluate_where_filter(meta, where):
                continue
            if where_document and not evaluate_where_document_filter(document, where_document):
                continue
            passing.append(rec["id"])

        return passing


# ---------------------------------------------------------------------------
# Stage 2 helper: fetch records that pass filter
# ---------------------------------------------------------------------------

def pre_filter_ids(
    all_records: List[Record],
    where: Optional[Dict],
    where_document: Optional[Dict],
) -> Optional[List[str]]:
    """
    Return a restricted candidate id list if any filter is active, else None
    (meaning 'search all').
    """
    if not where and not where_document:
        return None
    return MetadataFilter.filter(all_records, where, where_document)


# ---------------------------------------------------------------------------
# Stage 3: Citation Graph Enrichment (optional)
# ---------------------------------------------------------------------------

class CitationGraph:
    """
    In-memory citation graph: maps document id → list of cited/citing ids.

    Built lazily from ``routing_meta`` fields ``cites`` (list of ids) and
    ``cited_by`` (list of ids).
    """

    def __init__(self) -> None:
        self._cites:    Dict[str, List[str]] = {}   # id → ids it cites
        self._cited_by: Dict[str, List[str]] = {}   # id → ids that cite it

    def update(self, id_: str, routing_meta: Dict[str, Any]) -> None:
        cites    = routing_meta.get("cites") or []
        cited_by = routing_meta.get("cited_by") or []
        self._cites[id_]    = cites
        self._cited_by[id_] = cited_by

    def expand(
        self,
        ids: List[str],
        depth: int = 1,
        direction: str = "both",
    ) -> Set[str]:
        """
        Expand a seed set of ids via citation links.

        direction : "out" (what they cite), "in" (who cites them), "both"
        """
        expanded: Set[str] = set(ids)
        frontier = set(ids)
        for _ in range(depth):
            new_frontier: Set[str] = set()
            for id_ in frontier:
                if direction in ("out", "both"):
                    new_frontier.update(self._cites.get(id_, []))
                if direction in ("in", "both"):
                    new_frontier.update(self._cited_by.get(id_, []))
            new_frontier -= expanded
            expanded     |= new_frontier
            frontier      = new_frontier
            if not frontier:
                break
        return expanded


class CitationEnricher:
    """
    Optionally expands a result set with citation neighbours.

    Only activates when ``dynamic_retrieval_params.expand_citation_context``
    is True.
    """

    def __init__(self, citation_graph: CitationGraph) -> None:
        self._graph = citation_graph

    def enrich(
        self,
        result_ids: List[str],
        dynamic_retrieval_params: Optional[Dict[str, Any]],
    ) -> Set[str]:
        if not dynamic_retrieval_params:
            return set(result_ids)
        if not dynamic_retrieval_params.get("expand_citation_context", False):
            return set(result_ids)

        depth     = int(dynamic_retrieval_params.get("citation_depth", 1))
        direction = dynamic_retrieval_params.get("citation_direction", "both")
        return self._graph.expand(result_ids, depth=depth, direction=direction)


# ---------------------------------------------------------------------------
# Stage 4: Metadata-Weighted Re-ranker
# ---------------------------------------------------------------------------

class MetadataWeightedReranker:
    """
    Re-ranks candidate results by combining vector similarity with
    metadata-derived signals:

      • evidence_level_boost  (from EVIDENCE_LEVEL_WEIGHTS)
      • recency_boost         (year proximity to current_year)
      • journal_impact        (raw float from metadata)
      • citation_count        (proxy for importance)

    Final score = (1 - hybrid_weight) * similarity_score
                + hybrid_weight * metadata_score

    Higher score → better rank (returned distances are inverted scores).
    """

    def __init__(self, current_year: int = 2024) -> None:
        self._current_year = current_year

    def rerank(
        self,
        candidates: List[Tuple[float, str]],       # (distance, id)
        records_by_id: Dict[str, Record],
        dynamic_retrieval_params: Optional[Dict[str, Any]] = None,
        n_results: int = 10,
    ) -> List[Tuple[float, str]]:
        """
        Rerank and return top n_results (distance, id) pairs.
        """
        if not candidates:
            return []

        params = dynamic_retrieval_params or {}
        hybrid_weight          = float(params.get("hybrid_weight", 0.3))
        prioritize_evidence    = bool(params.get("prioritize_high_evidence", False))
        boost_recent           = bool(params.get("boost_recent", False))
        recency_years          = int(params.get("recency_window_years", 5))
        evidence_weight        = 0.4 if prioritize_evidence else 0.2
        recency_weight         = 0.3 if boost_recent else 0.0
        journal_weight         = float(params.get("journal_impact_weight", 0.1))
        citation_weight        = float(params.get("citation_count_weight", 0.1))

        total_meta_weight = evidence_weight + recency_weight + journal_weight + citation_weight
        if total_meta_weight == 0:
            # Pure vector scoring
            return sorted(candidates)[:n_results]

        # Normalise meta weights
        ew = evidence_weight  / total_meta_weight
        rw = recency_weight   / total_meta_weight
        jw = journal_weight   / total_meta_weight
        cw = citation_count_weight = citation_weight / total_meta_weight

        scored: List[Tuple[float, str]] = []
        for dist, id_ in candidates:
            sim_score = 1.0 - min(dist, 1.0)   # cosine sim proxy

            rec  = records_by_id.get(id_, {})
            meta = rec.get("metadata") or {}

            # Evidence level
            ev_level   = str(meta.get("evidence_level", "unknown"))
            ev_score   = EVIDENCE_LEVEL_WEIGHTS.get(ev_level, 1.0) / 2.0   # normalise to ~[0,1]

            # Recency
            year       = safe_int(meta.get("year") or meta.get("publication_year"), 0)
            rec_score  = recency_score(year or None, self._current_year, recency_years)

            # Journal impact factor (normalised by a typical max of 50)
            ji_raw     = safe_float(meta.get("journal_impact") or meta.get("impact_factor"), 0.0)
            ji_score   = min(ji_raw / 50.0, 1.0)

            # Citation count (normalised by a typical max of 500)
            cit_raw    = safe_float(meta.get("citation_count") or meta.get("citations"), 0.0)
            cit_score  = min(cit_raw / 500.0, 1.0)

            meta_score = ew * ev_score + rw * rec_score + jw * ji_score + cw * cit_score

            final_score = (1.0 - hybrid_weight) * sim_score + hybrid_weight * meta_score
            # Convert back to distance-like (lower = better)
            final_dist  = 1.0 - final_score

            scored.append((final_dist, id_))

        scored.sort()
        return scored[:n_results]


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

class RetrievalPipeline:
    """
    Orchestrates all retrieval stages.

    Consumers call ``run()``; the return value matches ChromaDB query output
    format (dict of lists-of-lists).
    """

    def __init__(
        self,
        citation_graph: Optional[CitationGraph] = None,
        current_year: int = 2024,
    ) -> None:
        self._citation_graph = citation_graph or CitationGraph()
        self._enricher       = CitationEnricher(self._citation_graph)
        self._reranker       = MetadataWeightedReranker(current_year=current_year)

    # ------------------------------------------------------------------

    def run(
        self,
        *,
        query_vectors:             List[np.ndarray],
        all_records:               List[Record],
        records_by_id:             Dict[str, Record],
        index_search_fn,           # callable(query_vec, k, cand_ids) → [(dist, id)]
        n_results:                 int                      = 10,
        where:                     Optional[Dict]           = None,
        where_document:            Optional[Dict]           = None,
        include:                   List[str]                = None,
        dynamic_retrieval_params:  Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List]:
        """
        Execute the full retrieval pipeline for a batch of query vectors.

        Returns a ChromaDB-compatible result dict.
        """
        if include is None:
            include = ["metadatas", "documents", "distances"]

        # --- Stage 1: Metadata pre-filter --------------------------------
        candidate_ids: Optional[List[str]] = pre_filter_ids(
            all_records, where, where_document
        )

        # Ask for extra candidates to allow for re-ranking headroom
        k_fetch = n_results * 4 if dynamic_retrieval_params else n_results * 2
        k_fetch = max(k_fetch, n_results)

        result_ids_list:       List[List[str]]             = []
        result_distances_list: List[List[float]]           = []
        result_docs_list:      List[List[Optional[str]]]   = []
        result_meta_list:      List[List[Optional[Dict]]]  = []
        result_emb_list:       List[Optional[List]]        = []

        for query_vec in query_vectors:
            # --- Stage 2: Vector search ---------------------------------
            raw_results: List[Tuple[float, str]] = index_search_fn(
                query_vec, k_fetch, candidate_ids
            )

            # --- Stage 3: Citation enrichment ---------------------------
            seed_ids = [id_ for _, id_ in raw_results]
            enriched_ids = self._enricher.enrich(seed_ids, dynamic_retrieval_params)
            # Add enriched ids that aren't already in raw_results
            extra_enriched = enriched_ids - set(seed_ids)
            if extra_enriched:
                # Compute distances for enriched ids
                for eid in extra_enriched:
                    rec = records_by_id.get(eid)
                    if rec and rec.get("embedding") is not None:
                        from medchroma.utils import cosine_distance
                        d = cosine_distance(query_vec, rec["embedding"])
                        raw_results.append((d, eid))

            # --- Stage 4: Re-ranking ------------------------------------
            reranked = self._reranker.rerank(
                raw_results,
                records_by_id,
                dynamic_retrieval_params=dynamic_retrieval_params,
                n_results=n_results,
            )

            # --- Assemble per-query output ------------------------------
            q_ids    = [id_  for _, id_  in reranked]
            q_dists  = [dist for dist, _ in reranked]

            result_ids_list.append(q_ids)
            result_distances_list.append(q_dists)

            q_docs  = []
            q_metas = []
            q_embs  = []
            for id_ in q_ids:
                rec  = records_by_id.get(id_, {})
                q_docs.append(rec.get("document") if "documents" in include else None)
                q_metas.append(rec.get("metadata") if "metadatas" in include else None)
                emb = rec.get("embedding")
                q_embs.append(emb.tolist() if emb is not None and "embeddings" in include else None)

            result_docs_list.append(q_docs)
            result_meta_list.append(q_metas)
            result_emb_list.append(q_embs if "embeddings" in include else None)

        # --- Build return dict ------------------------------------------
        output: Dict[str, Any] = {"ids": result_ids_list}

        if "distances" in include:
            output["distances"] = result_distances_list
        else:
            output["distances"] = None

        if "documents" in include:
            output["documents"] = result_docs_list
        else:
            output["documents"] = None

        if "metadatas" in include:
            output["metadatas"] = result_meta_list
        else:
            output["metadatas"] = None

        if "embeddings" in include:
            output["embeddings"] = result_emb_list
        else:
            output["embeddings"] = None

        return output
