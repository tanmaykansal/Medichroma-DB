# MedChroma — Drop-in ChromaDB-compatible Vector DB for Medical Research

A fully custom, zero-ChromaDB-dependency vector database library with
an **identical public API** to ChromaDB, extended with dynamic
multi-parameter indexing optimised for medical and research articles.

---

## Package Structure

```
medchroma/
├── __init__.py        # Public exports + ChromaDB-compat aliases
├── config.py          # Domain defaults, evidence weights, HNSW params
├── utils.py           # Filters ($eq/$in/$and…), chunking, cosine math
├── embedding.py       # Hash / TF-IDF / sentence-transformers + EmbeddingRouter
├── storage.py         # SQLite metadata store + numpy vector store
├── index_engine.py    # FlatIndex, HNSWIndex, IVFIndex + IndexRouter
├── retrieval.py       # MetadataFilter → VectorSearch → CitationEnrich → Rerank
├── collection.py      # ChromaDB-compatible Collection (all methods)
└── client.py          # Client / EphemeralClient / PersistentClient
examples/
└── medical_articles_demo.py
tests/
└── test_api_compat.py   # 54 tests (API compat + dynamic indexing + index engines)
requirements.txt
```

---

## Installation

```bash
pip install numpy scipy          # core deps
# optional for sentence-transformer embeddings:
pip install sentence-transformers
```

---

## Quick Start (drop-in replacement for ChromaDB)

```python
import medchroma                          # was: import chromadb

client = medchroma.Client()               # was: chromadb.Client()
col    = client.create_collection("papers")

col.add(
    ids=["doc1", "doc2"],
    documents=["Aspirin reduces fever.", "Statins lower LDL cholesterol."],
    metadatas=[{"domain": "pharmacology"}, {"domain": "cardiology"}],
)

results = col.query(
    query_texts=["cholesterol treatment"],
    n_results=1,
)
print(results["ids"][0][0])   # → "doc2"
```

---

## Medical-Specific Extensions

### `dynamic_index_params` (on `add` / `upsert`)

Controls index routing, chunking strategy and embedding model per batch:

```python
col.add(
    ids=["rct001"],
    documents=["A randomised double-blind trial of..."],
    metadatas=[{
        "article_type":   "clinical_trial",
        "evidence_level": "II",
        "domain":         "cardiology",
        "year":           2023,
        "journal_impact": 35.0,
        "citation_count": 120,
        "cites":          ["rct002", "meta003"],   # citation graph
    }],
    dynamic_index_params={
        "article_type":       "clinical_trial",
        "evidence_level":     "II",
        "domain":             "cardiology",
        "chunking_mode":      "adaptive",          # fixed|semantic|citation-boundary|adaptive
        "embedding_strategy": "tfidf",             # hash|tfidf|sentence|paragraph
        "citation_density":   "moderate",          # sparse|moderate|dense
    },
)
```

### `dynamic_retrieval_params` (on `query`)

Controls re-ranking and citation expansion at query time:

```python
results = col.query(
    query_texts=["cardiac outcomes in RCTs"],
    n_results=10,
    dynamic_retrieval_params={
        "prioritize_high_evidence":  True,   # weight evidence level I/II higher
        "boost_recent":              True,   # up-weight papers from last N years
        "recency_window_years":      5,
        "hybrid_weight":             0.4,    # 40% metadata signal, 60% vector sim
        "expand_citation_context":   True,   # include cited/citing papers
        "citation_depth":            1,
        "citation_direction":        "both", # out|in|both
        "journal_impact_weight":     0.1,
        "citation_count_weight":     0.1,
    },
)
```

---

## Architecture

```
add() ───► EmbeddingRouter ──► adaptive_chunk() ──► TFIDFEmbeddingFn
                                                          │
                                                     StorageBackend
                                                    (SQLite + numpy)
                                                          │
                                                      IndexRouter
                                              ┌───────────┴──────────┐
                                           FlatIndex           HNSWIndex
                                         (< 200 items)       (≥ 200 items)

query() ──► MetadataFilter ──► IndexRouter.search()
                                    │
                              CitationEnricher
                                    │
                          MetadataWeightedReranker
                     (evidence_level × recency × journal_impact)
                                    │
                             ChromaDB-format result dict
```

### Index Routing Logic

| Article type       | Default index | Chunk mode        | Chunk size |
|--------------------|---------------|-------------------|------------|
| clinical_trial     | HNSW          | adaptive          | 512        |
| systematic_review  | HNSW          | citation-boundary | 768        |
| meta_analysis      | HNSW          | citation-boundary | 1024       |
| case_report        | Flat          | fixed             | 256        |
| preprint           | HNSW          | semantic          | 512        |
| review_article     | HNSW          | semantic          | 768        |

Collections < 200 items auto-use `FlatIndex` (exact recall) regardless
of article type, then auto-upgrade to HNSW at the threshold.

### Storage Layout

```
.medchroma_data/
└── <collection_name>/
    ├── metadata.db   ← SQLite: id, document, metadata JSON, routing_meta JSON
    ├── vectors.npy   ← numpy float32 (N, D) matrix
    └── ids.pkl       ← ordered list of ids parallel to vectors.npy
```

---

## Running Tests

```bash
python tests/test_api_compat.py       # plain Python runner
# or with pytest:
pytest tests/ -v
```

---

## Extending the Library

### Custom embedding function

```python
from medchroma.embedding import BaseEmbeddingFunction
import numpy as np

class MyEmbedder(BaseEmbeddingFunction):
    @property
    def dim(self) -> int:
        return 768

    def __call__(self, input):
        # call your model here
        return [np.random.randn(768).tolist() for _ in input]

col = client.create_collection("custom", embedding_function=MyEmbedder())
```

### Custom re-ranker

Sub-class `medchroma.retrieval.MetadataWeightedReranker`, override
`rerank()`, then pass it into `RetrievalPipeline(reranker=...)`.

### Adding a new index type

1. Sub-class `medchroma.index_engine.BaseIndex`
2. Implement `add`, `search`, `delete`, `rebuild`, `__len__`
3. Register the type constant in `config.py`
4. Add a branch in `IndexRouter._make_index()`

---

## External Dependencies

| Package    | Required | Purpose                             |
|------------|----------|-------------------------------------|
| numpy      | ✅ Yes   | Vector math, storage                |
| scipy      | Optional | SVD projection in TFIDFEmbedding    |
| sqlite3    | ✅ Yes   | Built-in Python stdlib              |
| sentence-transformers | Optional | High-quality embeddings  |
