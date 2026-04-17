"""
medchroma/config.py
-------------------
Central configuration for dynamic indexing parameters, domain defaults,
evidence-level weights, and storage settings.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


# ---------------------------------------------------------------------------
# Index-type constants
# ---------------------------------------------------------------------------
INDEX_FLAT = "flat"       # Brute-force exact search
INDEX_HNSW = "hnsw"       # Hierarchical Navigable Small World (approx.)
INDEX_IVF  = "ivf"        # Inverted File Index (approx., cluster-based)

# ---------------------------------------------------------------------------
# Embedding-strategy constants
# ---------------------------------------------------------------------------
EMBED_HASH       = "hash"        # Random-projection hash (zero deps, default)
EMBED_TFIDF      = "tfidf"       # Online TF-IDF + SVD
EMBED_SENTENCE   = "sentence"    # sentence-transformers (optional)
EMBED_PARAGRAPH  = "paragraph"   # paragraph-level (maps to sentence strategy)
EMBED_SECTION    = "section"     # section-level
EMBED_CITATION   = "citation-context"

# ---------------------------------------------------------------------------
# Chunking-mode constants
# ---------------------------------------------------------------------------
CHUNK_FIXED    = "fixed"
CHUNK_SEMANTIC = "semantic"
CHUNK_CITATION = "citation-boundary"
CHUNK_ADAPTIVE = "adaptive"

# ---------------------------------------------------------------------------
# Article-type → index defaults
# ---------------------------------------------------------------------------
ARTICLE_TYPE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "clinical_trial": {
        "index_type":       INDEX_HNSW,
        "chunk_mode":       CHUNK_ADAPTIVE,
        "chunk_size":       512,
        "embed_strategy":   EMBED_TFIDF,
        "evidence_boost":   1.4,
    },
    "systematic_review": {
        "index_type":       INDEX_HNSW,
        "chunk_mode":       CHUNK_CITATION,
        "chunk_size":       768,
        "embed_strategy":   EMBED_TFIDF,
        "evidence_boost":   1.5,
    },
    "case_report": {
        "index_type":       INDEX_FLAT,
        "chunk_mode":       CHUNK_FIXED,
        "chunk_size":       256,
        "embed_strategy":   EMBED_HASH,
        "evidence_boost":   0.8,
    },
    "preprint": {
        "index_type":       INDEX_HNSW,
        "chunk_mode":       CHUNK_SEMANTIC,
        "chunk_size":       512,
        "embed_strategy":   EMBED_TFIDF,
        "evidence_boost":   0.7,
    },
    "meta_analysis": {
        "index_type":       INDEX_HNSW,
        "chunk_mode":       CHUNK_CITATION,
        "chunk_size":       1024,
        "embed_strategy":   EMBED_TFIDF,
        "evidence_boost":   1.6,
    },
    "review_article": {
        "index_type":       INDEX_HNSW,
        "chunk_mode":       CHUNK_SEMANTIC,
        "chunk_size":       768,
        "embed_strategy":   EMBED_TFIDF,
        "evidence_boost":   1.2,
    },
    "default": {
        "index_type":       INDEX_HNSW,
        "chunk_mode":       CHUNK_FIXED,
        "chunk_size":       512,
        "embed_strategy":   EMBED_TFIDF,
        "evidence_boost":   1.0,
    },
}

# ---------------------------------------------------------------------------
# Evidence-level → numeric weight
# ---------------------------------------------------------------------------
EVIDENCE_LEVEL_WEIGHTS: Dict[str, float] = {
    "I":    2.0,   # Systematic review / meta-analysis of RCTs
    "II":   1.7,   # Well-designed RCT
    "III":  1.4,   # Cohort / case-control
    "IV":   1.1,   # Case series / case reports
    "V":    0.8,   # Expert opinion
    "unknown": 1.0,
}

# ---------------------------------------------------------------------------
# Domain → embedding dimensionality hint
# ---------------------------------------------------------------------------
DOMAIN_DIM_HINTS: Dict[str, int] = {
    "oncology":      384,
    "cardiology":    256,
    "neuroscience":  384,
    "pharmacology":  256,
    "radiology":     256,
    "immunology":    384,
    "genomics":      512,
    "default":       256,
}

# ---------------------------------------------------------------------------
# Citation density → chunking aggressiveness
# ---------------------------------------------------------------------------
CITATION_DENSITY_CHUNK_MULT: Dict[str, float] = {
    "sparse":   1.5,
    "moderate": 1.0,
    "dense":    0.6,
}

# ---------------------------------------------------------------------------
# HNSW hyper-parameters per collection size
# ---------------------------------------------------------------------------
HNSW_PARAMS_BY_SIZE: List[Dict[str, Any]] = [
    # (max_size, M, ef_construction, ef_search)
    {"max_size": 500,    "M": 8,  "ef_construction": 100, "ef_search": 32},
    {"max_size": 5_000,  "M": 16, "ef_construction": 200, "ef_search": 50},
    {"max_size": 50_000, "M": 32, "ef_construction": 400, "ef_search": 100},
    {"max_size": 999_999,"M": 48, "ef_construction": 500, "ef_search": 150},
]

# ---------------------------------------------------------------------------
# IVF parameters
# ---------------------------------------------------------------------------
IVF_DEFAULT_N_CLUSTERS = 32
IVF_DEFAULT_N_PROBE    = 4

# ---------------------------------------------------------------------------
# Auto-switch from flat → hnsw
# ---------------------------------------------------------------------------
AUTO_INDEX_THRESHOLD = 200   # collections larger than this get HNSW

# ---------------------------------------------------------------------------
# Storage defaults
# ---------------------------------------------------------------------------
DEFAULT_EMBEDDING_DIM = 256
DEFAULT_PERSIST_DIR   = ".medchroma_data"
VECTORS_FILENAME      = "vectors.npy"
IDS_FILENAME          = "ids.pkl"
DB_FILENAME           = "metadata.db"

# ---------------------------------------------------------------------------
# Temporal focus helpers
# ---------------------------------------------------------------------------
TEMPORAL_FOCUS_RECENT_YEARS: Dict[str, Optional[int]] = {
    "recent_5y":  5,
    "recent_10y": 10,
    "historical": None,  # no recency boost
    "rolling":    3,
}


@dataclass
class CollectionConfig:
    """Runtime configuration for a single collection."""
    name: str
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    index_type: str = INDEX_HNSW
    persist_dir: str = DEFAULT_PERSIST_DIR
    hnsw_M: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 50
    ivf_n_clusters: int = IVF_DEFAULT_N_CLUSTERS
    ivf_n_probe: int = IVF_DEFAULT_N_PROBE
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update_hnsw_params(self, n_items: int) -> None:
        """Adjust HNSW hyper-parameters based on current collection size."""
        for row in HNSW_PARAMS_BY_SIZE:
            if n_items <= row["max_size"]:
                self.hnsw_M               = row["M"]
                self.hnsw_ef_construction = row["ef_construction"]
                self.hnsw_ef_search       = row["ef_search"]
                return
        last = HNSW_PARAMS_BY_SIZE[-1]
        self.hnsw_M               = last["M"]
        self.hnsw_ef_construction = last["ef_construction"]
        self.hnsw_ef_search       = last["ef_search"]


@dataclass
class MedChromaSettings:
    """Global library settings."""
    persist_directory: str = DEFAULT_PERSIST_DIR
    default_embedding_dim: int = DEFAULT_EMBEDDING_DIM
    auto_index_threshold: int = AUTO_INDEX_THRESHOLD
    allow_reset: bool = True
    anonymized_telemetry: bool = False  # Chroma compat field (ignored)
