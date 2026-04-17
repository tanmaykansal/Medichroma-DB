"""
medchroma
=========
Drop-in ChromaDB-compatible vector database library optimised for
medical and research article retrieval.

Quick start
-----------
>>> import medchroma
>>> client = medchroma.Client()                        # or EphemeralClient()
>>> col    = client.create_collection("papers")
>>> col.add(ids=["doc1"], documents=["Aspirin reduces fever."])
>>> results = col.query(query_texts=["fever treatment"], n_results=1)

Extended usage with dynamic indexing parameters
-----------------------------------------------
>>> col.add(
...     ids=["rct001"],
...     documents=["A double-blind RCT of..."],
...     metadatas=[{"article_type": "clinical_trial", "evidence_level": "II"}],
...     dynamic_index_params={
...         "article_type":      "clinical_trial",
...         "evidence_level":    "II",
...         "domain":            "cardiology",
...         "chunking_mode":     "adaptive",
...         "embedding_strategy":"tfidf",
...     },
... )
>>> results = col.query(
...     query_texts=["cardiac outcomes RCT"],
...     n_results=5,
...     dynamic_retrieval_params={
...         "prioritize_high_evidence": True,
...         "boost_recent":             True,
...         "hybrid_weight":            0.4,
...     },
... )
"""

from medchroma.client import (
    Client,
    EphemeralClient,
    PersistentClient,
    _make_client,
)
from medchroma.collection import Collection
from medchroma.config import MedChromaSettings
from medchroma.embedding import (
    BaseEmbeddingFunction,
    HashEmbeddingFunction,
    TFIDFEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)

# ChromaDB compat: chromadb.Client() → medchroma.Client()
def _chroma_compat_client(settings=None):
    return _make_client(settings=settings)

__all__ = [
    "Client",
    "EphemeralClient",
    "PersistentClient",
    "Collection",
    "MedChromaSettings",
    "BaseEmbeddingFunction",
    "HashEmbeddingFunction",
    "TFIDFEmbeddingFunction",
    "SentenceTransformerEmbeddingFunction",
]

__version__ = "0.1.0"
