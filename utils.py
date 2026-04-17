"""
medchroma/utils.py
------------------
Shared utility helpers: ID generation, vector math, ChromaDB-style
`where` / `where_document` filter evaluation, and input validation.
"""

from __future__ import annotations

import hashlib
import uuid
import re
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def generate_id() -> str:
    """Generate a random UUID string (used as fallback id)."""
    return str(uuid.uuid4())


def deterministic_id(content: str) -> str:
    """SHA-256 based deterministic id from a content string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Vector math
# ---------------------------------------------------------------------------

def normalize_vector(v: np.ndarray) -> np.ndarray:
    """L2-normalize a vector in place (returns new array)."""
    norm = np.linalg.norm(v)
    if norm == 0.0:
        return v.copy()
    return v / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [−1, 1]."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance in [0, 2]."""
    return 1.0 - cosine_similarity(a, b)


def batch_cosine_distances(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Vectorised cosine distances between a single query and a (N, D) matrix.

    Returns shape (N,) float array of distances in [0, 2].
    """
    query_norm = np.linalg.norm(query)
    if query_norm == 0.0:
        return np.ones(len(matrix), dtype=np.float32)
    q = query / query_norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    mat_normed = matrix / norms
    sims = mat_normed @ q
    return (1.0 - sims).astype(np.float32)


# ---------------------------------------------------------------------------
# ChromaDB-compatible `where` filter evaluation
# ---------------------------------------------------------------------------

_SCALAR = (int, float, str, bool)


def _compare(value: Any, op: str, operand: Any) -> bool:
    """Apply a single comparison operator."""
    if op == "$eq":
        return value == operand
    if op == "$ne":
        return value != operand
    if op == "$in":
        return value in operand
    if op == "$nin":
        return value not in operand
    # Numeric comparisons
    try:
        v, o = float(value), float(operand)
    except (TypeError, ValueError):
        return False
    if op == "$gt":
        return v > o
    if op == "$gte":
        return v >= o
    if op == "$lt":
        return v < o
    if op == "$lte":
        return v <= o
    raise ValueError(f"Unknown operator: {op}")


def evaluate_where_filter(
    metadata: Dict[str, Any],
    where: Dict[str, Any],
) -> bool:
    """
    Evaluate a ChromaDB-style ``where`` filter against a metadata dict.

    Supported operators: $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $and, $or.
    A bare ``{"field": "value"}`` is treated as ``$eq``.
    """
    if not where:
        return True

    # Logical operators
    if "$and" in where:
        return all(evaluate_where_filter(metadata, clause) for clause in where["$and"])
    if "$or" in where:
        return any(evaluate_where_filter(metadata, clause) for clause in where["$or"])

    # Field-level operator(s)
    for field, condition in where.items():
        value = metadata.get(field)
        if isinstance(condition, dict):
            for op, operand in condition.items():
                if not _compare(value, op, operand):
                    return False
        else:
            # Bare equality shorthand
            if value != condition:
                return False

    return True


def evaluate_where_document_filter(
    document: Optional[str],
    where_document: Dict[str, Any],
) -> bool:
    """
    Evaluate a ChromaDB-style ``where_document`` filter.

    Supported operators: $contains, $not_contains.
    """
    if not where_document or document is None:
        return True

    if "$contains" in where_document:
        return where_document["$contains"] in document
    if "$not_contains" in where_document:
        return where_document["$not_contains"] not in document
    if "$and" in where_document:
        return all(
            evaluate_where_document_filter(document, c)
            for c in where_document["$and"]
        )
    if "$or" in where_document:
        return any(
            evaluate_where_document_filter(document, c)
            for c in where_document["$or"]
        )
    return True


# ---------------------------------------------------------------------------
# Input validation (mirrors ChromaDB error behaviour)
# ---------------------------------------------------------------------------

def validate_ids(ids: Any) -> List[str]:
    """Ensure ids is a non-empty list of strings."""
    if ids is None:
        raise ValueError("`ids` must be provided and cannot be None.")
    if isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, (list, tuple)):
        raise ValueError("`ids` must be a list of strings.")
    out = []
    for i in ids:
        if not isinstance(i, str):
            raise ValueError(f"All ids must be strings; got {type(i).__name__!r}.")
        out.append(i)
    if len(out) == 0:
        raise ValueError("`ids` list cannot be empty.")
    return out


def validate_embeddings(
    embeddings: Optional[List], expected_dim: Optional[int] = None
) -> Optional[List[np.ndarray]]:
    """Convert embeddings to list of float32 numpy arrays and validate dim."""
    if embeddings is None:
        return None
    out = []
    for i, e in enumerate(embeddings):
        arr = np.asarray(e, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Embedding at index {i} must be 1-D; got shape {arr.shape}.")
        if expected_dim is not None and arr.shape[0] != expected_dim:
            raise ValueError(
                f"Embedding at index {i} has dim {arr.shape[0]}; expected {expected_dim}."
            )
        out.append(arr)
    return out


def validate_metadatas(metadatas: Optional[List]) -> Optional[List[Dict]]:
    """Ensure metadatas is a list of dicts."""
    if metadatas is None:
        return None
    for i, m in enumerate(metadatas):
        if not isinstance(m, dict):
            raise ValueError(
                f"Metadata at index {i} must be a dict; got {type(m).__name__!r}."
            )
    return list(metadatas)


def validate_documents(documents: Optional[List]) -> Optional[List[Optional[str]]]:
    """Ensure documents is a list of strings (or None entries)."""
    if documents is None:
        return None
    out = []
    for i, d in enumerate(documents):
        if d is not None and not isinstance(d, str):
            raise ValueError(
                f"Document at index {i} must be a string or None; got {type(d).__name__!r}."
            )
        out.append(d)
    return out


def lengths_match(**kwargs: Optional[List]) -> None:
    """Raise ValueError if non-None lists have different lengths."""
    lengths = {k: len(v) for k, v in kwargs.items() if v is not None}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{k}={n}" for k, n in lengths.items())
        raise ValueError(f"Mismatched lengths: {detail}.")


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

def chunk_text_fixed(text: str, chunk_size: int, overlap: int = 50) -> List[str]:
    """Split text into fixed-size character chunks with optional overlap."""
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
    return chunks


def chunk_text_sentences(text: str, max_sentences: int = 5) -> List[str]:
    """Split text into sentence-group chunks."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i : i + max_sentences])
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_text_citation_boundary(text: str, max_chunk: int = 768) -> List[str]:
    """
    Split at citation markers (e.g. [1], [2,3], (Smith 2020)) while
    keeping chunks below max_chunk chars.
    """
    # Citation patterns: [n], [n,m], (Author Year)
    citation_re = re.compile(
        r"(\[\d+(?:,\s*\d+)*\]|\(\w[\w\s]+,?\s+\d{4}\))"
    )
    boundaries = [0]
    for m in citation_re.finditer(text):
        boundaries.append(m.end())
    boundaries.append(len(text))

    segments: List[str] = []
    for i in range(len(boundaries) - 1):
        seg = text[boundaries[i] : boundaries[i + 1]].strip()
        if seg:
            segments.append(seg)

    # Merge segments that are too short, split ones that are too long
    chunks: List[str] = []
    current = ""
    for seg in segments:
        if len(current) + len(seg) + 1 <= max_chunk:
            current = (current + " " + seg).strip()
        else:
            if current:
                chunks.append(current)
            current = seg[:max_chunk]
    if current:
        chunks.append(current)
    return chunks or [text]


def adaptive_chunk(
    text: str,
    article_type: Optional[str] = None,
    chunk_mode: str = "adaptive",
    chunk_size: int = 512,
) -> List[str]:
    """Dispatch to the appropriate chunking strategy."""
    if chunk_mode == "fixed":
        return chunk_text_fixed(text, chunk_size)
    if chunk_mode == "semantic":
        return chunk_text_sentences(text, max_sentences=max(3, chunk_size // 80))
    if chunk_mode == "citation-boundary":
        return chunk_text_citation_boundary(text, max_chunk=chunk_size)
    # adaptive: choose based on content heuristics
    citation_density = len(re.findall(r"\[\d+\]", text)) / max(len(text) / 100, 1)
    if citation_density > 2:
        return chunk_text_citation_boundary(text, max_chunk=chunk_size)
    sentence_count = len(re.split(r"[.!?]", text))
    if sentence_count > 20:
        return chunk_text_sentences(text, max_sentences=5)
    return chunk_text_fixed(text, chunk_size)


# ---------------------------------------------------------------------------
# Recency scoring
# ---------------------------------------------------------------------------

def recency_score(
    year: Optional[int],
    current_year: int = 2024,
    max_years: int = 5,
) -> float:
    """
    Return a [0, 1] recency score; 1.0 = current year, decays linearly.
    """
    if year is None:
        return 0.5
    delta = max(0, current_year - year)
    return max(0.0, 1.0 - delta / max(max_years, 1))


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def flatten_list(lst: Sequence) -> List:
    """One-level list flatten."""
    result = []
    for item in lst:
        if isinstance(item, (list, tuple)):
            result.extend(item)
        else:
            result.append(item)
    return result


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
