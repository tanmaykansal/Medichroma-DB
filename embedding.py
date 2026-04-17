"""
medchroma/embedding.py
----------------------
Pluggable embedding functions for MedChroma.

Hierarchy
---------
BaseEmbeddingFunction          (ABC)
 ├── HashEmbeddingFunction     (default, zero extra deps)
 ├── TFIDFEmbeddingFunction    (TF-IDF + truncated SVD, needs scipy)
 └── SentenceTransformerEmbeddingFunction  (optional, needs sentence-transformers)

EmbeddingRouter                – selects strategy from dynamic_index_params
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from medchroma.config import (
    DEFAULT_EMBEDDING_DIM,
    DOMAIN_DIM_HINTS,
    EMBED_HASH,
    EMBED_SENTENCE,
    EMBED_TFIDF,
)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseEmbeddingFunction(ABC):
    """Abstract embedding function compatible with ChromaDB's protocol."""

    @abstractmethod
    def __call__(self, input: List[str]) -> List[List[float]]:
        """Embed a list of texts; return list of float vectors."""
        ...

    @property
    @abstractmethod
    def dim(self) -> int:
        """Output dimensionality."""
        ...


# ---------------------------------------------------------------------------
# Hash-based random-projection embedding (always available)
# ---------------------------------------------------------------------------

class HashEmbeddingFunction(BaseEmbeddingFunction):
    """
    Random-projection hash embedding.

    Each text is tokenised into character n-grams; each n-gram is hashed to a
    bucket index; the count vector is projected to a fixed-dim space via a
    seeded random projection matrix.  Deterministic and fast.

    Parameters
    ----------
    dim :     output dimension (default 256)
    n_min :   min n-gram size (default 2)
    n_max :   max n-gram size (default 4)
    seed :    RNG seed for the projection matrix
    """

    def __init__(
        self,
        dim: int = DEFAULT_EMBEDDING_DIM,
        n_min: int = 2,
        n_max: int = 4,
        seed: int = 42,
    ) -> None:
        self._dim   = dim
        self.n_min  = n_min
        self.n_max  = n_max
        self._seed  = seed
        # Sparse bucket count → we project from bucket space (65536) to dim
        self._bucket_size = 65536
        rng = np.random.RandomState(seed)
        # Projection matrix  (bucket_size, dim) — kept in float16 to save RAM
        self._proj = rng.randn(self._bucket_size, dim).astype(np.float16)

    @property
    def dim(self) -> int:
        return self._dim

    def _ngrams(self, text: str) -> Counter:
        text = text.lower()
        counts: Counter = Counter()
        for n in range(self.n_min, self.n_max + 1):
            for i in range(len(text) - n + 1):
                gram = text[i : i + n]
                bucket = int(hashlib.md5(gram.encode()).hexdigest(), 16) % self._bucket_size
                counts[bucket] += 1
        return counts

    def _embed_one(self, text: str) -> np.ndarray:
        counts = self._ngrams(text)
        if not counts:
            return np.zeros(self._dim, dtype=np.float32)
        buckets = np.fromiter(counts.keys(), dtype=np.int32)
        weights = np.fromiter(counts.values(), dtype=np.float32)
        # Weighted sum of projection rows
        vecs = self._proj[buckets].astype(np.float32)  # (k, dim)
        emb = (vecs * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb

    def __call__(self, input: List[str]) -> List[List[float]]:
        return [self._embed_one(t).tolist() for t in input]


# ---------------------------------------------------------------------------
# TF-IDF + truncated SVD (LSA) embedding
# ---------------------------------------------------------------------------

class TFIDFEmbeddingFunction(BaseEmbeddingFunction):
    """
    Online TF-IDF with incremental vocabulary and truncated SVD projection.

    The vocabulary and IDF weights grow as documents are added via
    ``partial_fit()``.  At inference time the current IDF model is used.
    If the vocabulary is too small, projection falls back to a padded zero
    vector.

    Requires: scipy (for SVD)
    """

    def __init__(
        self,
        dim: int = DEFAULT_EMBEDDING_DIM,
        max_features: int = 20_000,
        min_df: int = 1,
        sublinear_tf: bool = True,
    ) -> None:
        self._dim          = dim
        self.max_features  = max_features
        self.min_df        = min_df
        self.sublinear_tf  = sublinear_tf

        self._vocab: Dict[str, int] = {}          # term → col_index
        self._df:    Dict[str, int] = defaultdict(int)   # term → doc count
        self._n_docs: int = 0
        self._idf_vector: Optional[np.ndarray] = None   # shape (vocab_size,)
        self._svd_components: Optional[np.ndarray] = None  # shape (dim, vocab_size)
        self._svd_dirty = True
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self._dim

    # -- Tokenisation --------------------------------------------------------

    _TOKEN_RE = re.compile(r"[a-z]{2,}")

    def _tokenise(self, text: str) -> List[str]:
        return self._TOKEN_RE.findall(text.lower())

    # -- Incremental vocabulary update ---------------------------------------

    def partial_fit(self, documents: List[str]) -> None:
        """Update IDF statistics with new documents (thread-safe)."""
        with self._lock:
            for doc in documents:
                tokens = set(self._tokenise(doc))
                for t in tokens:
                    if t not in self._vocab and len(self._vocab) < self.max_features:
                        self._vocab[t] = len(self._vocab)
                    self._df[t] += 1
                self._n_docs += 1
            # Recompute IDF
            n = max(self._n_docs, 1)
            size = len(self._vocab)
            if size == 0:
                return
            idf = np.zeros(size, dtype=np.float32)
            for term, idx in self._vocab.items():
                df = max(self._df[term], 1)
                idf[idx] = float(np.log((n + 1) / (df + 1)) + 1.0)
            self._idf_vector = idf
            self._svd_dirty = True  # Invalidate SVD projection

    def _tf(self, tokens: List[str]) -> np.ndarray:
        """Raw or log(1+tf) vector."""
        size = len(self._vocab)
        tf = np.zeros(size, dtype=np.float32)
        counts = Counter(tokens)
        for term, cnt in counts.items():
            idx = self._vocab.get(term)
            if idx is not None:
                tf[idx] = math.log1p(cnt) if self.sublinear_tf else float(cnt)
        return tf

    def _tfidf(self, tokens: List[str]) -> np.ndarray:
        tf = self._tf(tokens)
        if self._idf_vector is not None:
            size = min(len(tf), len(self._idf_vector))
            tf[:size] *= self._idf_vector[:size]
        return tf

    def _svd_project(self, tfidf_vec: np.ndarray) -> np.ndarray:
        """Project tfidf vector into self._dim space."""
        # If we have a trained SVD projection, use it
        if self._svd_components is not None and not self._svd_dirty:
            proj = self._svd_components @ tfidf_vec  # (dim,)
        else:
            # Fallback: random-projection via seeded matrix
            vocab_size = len(self._vocab)
            if vocab_size == 0:
                return np.zeros(self._dim, dtype=np.float32)
            rng = np.random.RandomState(42)
            proj_mat = rng.randn(self._dim, vocab_size).astype(np.float32)
            proj_mat /= np.linalg.norm(proj_mat, axis=1, keepdims=True).clip(min=1e-8)
            n = min(len(tfidf_vec), vocab_size)
            proj = proj_mat[:, :n] @ tfidf_vec[:n]
        norm = np.linalg.norm(proj)
        return (proj / norm).astype(np.float32) if norm > 0 else proj.astype(np.float32)

    def fit_svd(self, corpus: List[str]) -> None:
        """
        Optional: fit a truncated-SVD projection from a corpus.
        Requires scipy.
        """
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.linalg import svds
        except ImportError:
            return  # Fall back to random projection

        self.partial_fit(corpus)
        vocab_size = len(self._vocab)
        if vocab_size < self._dim:
            return

        with self._lock:
            rows, cols, vals = [], [], []
            for doc_idx, doc in enumerate(corpus):
                tokens = self._tokenise(doc)
                vec = self._tfidf(tokens)
                for col_idx, val in enumerate(vec):
                    if val != 0.0:
                        rows.append(doc_idx)
                        cols.append(col_idx)
                        vals.append(val)
            mat = csr_matrix(
                (vals, (rows, cols)),
                shape=(len(corpus), vocab_size),
                dtype=np.float32,
            )
            k = min(self._dim, min(mat.shape) - 1)
            if k < 1:
                return
            try:
                _, _, Vt = svds(mat, k=k)
                self._svd_components = Vt.astype(np.float32)  # (k, vocab_size)
                self._svd_dirty = False
            except Exception:
                pass

    def __call__(self, input: List[str]) -> List[List[float]]:
        # Ensure the vocabulary has seen these docs
        self.partial_fit(input)
        results = []
        for text in input:
            tokens = self._tokenise(text)
            if not tokens:
                results.append([0.0] * self._dim)
                continue
            tfidf_vec = self._tfidf(tokens)
            projected = self._svd_project(tfidf_vec)
            # Pad or truncate to self._dim
            if len(projected) < self._dim:
                projected = np.pad(projected, (0, self._dim - len(projected)))
            else:
                projected = projected[: self._dim]
            results.append(projected.tolist())
        return results


# ---------------------------------------------------------------------------
# Optional sentence-transformers wrapper
# ---------------------------------------------------------------------------

class SentenceTransformerEmbeddingFunction(BaseEmbeddingFunction):
    """
    Wraps ``sentence_transformers.SentenceTransformer``.

    Only usable if ``sentence-transformers`` is installed.  Falls back to
    ``HashEmbeddingFunction`` if the import fails.

    Parameters
    ----------
    model_name : HuggingFace model identifier
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(model_name)
            self._dim_val = self._model.get_sentence_embedding_dimension()
            self._available = True
        except ImportError:
            self._model = None
            self._available = False
            self._fallback = HashEmbeddingFunction(dim=DEFAULT_EMBEDDING_DIM)
            self._dim_val = DEFAULT_EMBEDDING_DIM

    @property
    def dim(self) -> int:
        return self._dim_val

    def __call__(self, input: List[str]) -> List[List[float]]:
        if not self._available:
            return self._fallback(input)
        embeddings = self._model.encode(input, convert_to_numpy=True)
        return [e.tolist() for e in embeddings]


# ---------------------------------------------------------------------------
# Embedding Router
# ---------------------------------------------------------------------------

class EmbeddingRouter:
    """
    Selects and caches embedding functions based on ``dynamic_index_params``.

    Caches by (strategy, dim) key so the same function object is reused.
    """

    def __init__(self, default_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._default_dim = default_dim
        self._cache: Dict[Tuple, BaseEmbeddingFunction] = {}
        self._lock = threading.Lock()

    def get(
        self,
        dynamic_index_params: Optional[Dict[str, Any]] = None,
    ) -> BaseEmbeddingFunction:
        """
        Return the appropriate embedding function.

        Priority order (from dynamic_index_params):
          1. ``embedding_function`` (callable instance already provided)
          2. ``embedding_strategy`` key → selects class
          3. ``domain`` key → adjusts dim via DOMAIN_DIM_HINTS
        """
        if dynamic_index_params is None:
            dynamic_index_params = {}

        # 1. Pre-built function provided directly
        if "embedding_function" in dynamic_index_params:
            fn = dynamic_index_params["embedding_function"]
            if callable(fn):
                return fn

        strategy = dynamic_index_params.get("embedding_strategy", EMBED_TFIDF)
        domain   = dynamic_index_params.get("domain", "default")
        dim      = dynamic_index_params.get(
            "embedding_dim",
            DOMAIN_DIM_HINTS.get(domain, self._default_dim),
        )

        cache_key = (strategy, dim)
        with self._lock:
            if cache_key not in self._cache:
                self._cache[cache_key] = self._build(strategy, dim)
            return self._cache[cache_key]

    def _build(self, strategy: str, dim: int) -> BaseEmbeddingFunction:
        if strategy == EMBED_HASH:
            return HashEmbeddingFunction(dim=dim)
        if strategy in (EMBED_SENTENCE, "paragraph", "section", "citation-context"):
            fn = SentenceTransformerEmbeddingFunction()
            if fn._available:
                return fn
            # fall through to TFIDF if sentence-transformers not installed
        # Default / TFIDF
        return TFIDFEmbeddingFunction(dim=dim)


# ---------------------------------------------------------------------------
# Default instance (module-level singleton)
# ---------------------------------------------------------------------------

_default_router = EmbeddingRouter()


def get_default_embedding_function(
    dim: int = DEFAULT_EMBEDDING_DIM,
) -> BaseEmbeddingFunction:
    """Return a TFIDFEmbeddingFunction with the given output dimension."""
    return TFIDFEmbeddingFunction(dim=dim)
