"""
tests/test_api_compat.py
------------------------
Tests verifying ChromaDB API compatibility and MedChroma's custom engine.

Run with:
    python -m pytest tests/ -v
    # or without pytest:
    python tests/test_api_compat.py
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest
import numpy as np


# ---------------------------------------------------------------------------
# Base test mix-in that all client flavours share
# ---------------------------------------------------------------------------

class _CollectionAPITests:
    """Mixin — subclasses must implement self.col and self.client."""

    # ------------------------------------------------------------------
    #  add / count / peek
    # ------------------------------------------------------------------

    def test_add_and_count(self):
        self.col.add(ids=["a", "b", "c"], documents=["alpha", "beta", "gamma"])
        self.assertEqual(self.col.count(), 3)

    def test_add_with_embeddings(self):
        vecs = [[0.1] * 256, [0.2] * 256]
        self.col.add(ids=["v1", "v2"], embeddings=vecs)
        self.assertEqual(self.col.count(), 2)

    def test_add_with_metadatas(self):
        self.col.add(
            ids=["m1"],
            documents=["test doc"],
            metadatas=[{"domain": "oncology", "year": 2022}],
        )
        rec = self.col.get(ids=["m1"], include=["metadatas"])
        self.assertEqual(rec["metadatas"][0]["domain"], "oncology")

    def test_peek(self):
        self.col.add(ids=["p1", "p2"], documents=["doc1", "doc2"])
        result = self.col.peek(limit=1)
        self.assertIn("ids", result)
        self.assertEqual(len(result["ids"]), 1)

    def test_upsert_idempotent(self):
        self.col.upsert(ids=["u1"], documents=["original"])
        self.col.upsert(ids=["u1"], documents=["updated"])
        self.assertEqual(self.col.count(), 1)
        rec = self.col.get(ids=["u1"], include=["documents"])
        self.assertEqual(rec["documents"][0], "updated")

    # ------------------------------------------------------------------
    #  query
    # ------------------------------------------------------------------

    def test_query_returns_structure(self):
        self.col.add(ids=["q1", "q2", "q3"], documents=["fever", "pain", "cancer"])
        result = self.col.query(query_texts=["fever treatment"], n_results=2)
        self.assertIn("ids", result)
        self.assertIn("distances", result)
        self.assertIn("metadatas", result)
        self.assertIn("documents", result)
        self.assertEqual(len(result["ids"]), 1)        # one query
        self.assertLessEqual(len(result["ids"][0]), 2) # n_results=2

    def test_query_multi_query(self):
        self.col.add(ids=["x1", "x2"], documents=["heart disease", "lung cancer"])
        result = self.col.query(query_texts=["heart", "lung"], n_results=1)
        self.assertEqual(len(result["ids"]), 2)  # two queries

    def test_query_with_embeddings(self):
        self.col.add(ids=["e1"], embeddings=[[0.5] * 256])
        result = self.col.query(query_embeddings=[[0.5] * 256], n_results=1)
        self.assertEqual(result["ids"][0][0], "e1")

    def test_query_include_embeddings(self):
        self.col.add(ids=["emb1"], documents=["test"])
        result = self.col.query(
            query_texts=["test"],
            n_results=1,
            include=["embeddings", "documents", "distances"],
        )
        self.assertIsNotNone(result.get("embeddings"))

    def test_query_no_texts_or_embeddings_raises(self):
        with self.assertRaises(ValueError):
            self.col.query(n_results=1)

    # ------------------------------------------------------------------
    #  where filters
    # ------------------------------------------------------------------

    def test_where_eq_filter(self):
        self.col.add(
            ids=["w1", "w2"],
            documents=["doc A", "doc B"],
            metadatas=[{"domain": "cardiology"}, {"domain": "oncology"}],
        )
        result = self.col.query(
            query_texts=["doc"],
            n_results=5,
            where={"domain": "cardiology"},
        )
        self.assertTrue(all(id_ == "w1" for id_ in result["ids"][0]))

    def test_where_in_filter(self):
        self.col.add(
            ids=["f1", "f2", "f3"],
            documents=["a", "b", "c"],
            metadatas=[
                {"level": "I"},
                {"level": "III"},
                {"level": "V"},
            ],
        )
        result = self.col.query(
            query_texts=["a"],
            n_results=5,
            where={"level": {"$in": ["I", "III"]}},
        )
        for id_ in result["ids"][0]:
            self.assertIn(id_, ["f1", "f2"])

    def test_where_and_filter(self):
        self.col.add(
            ids=["and1", "and2"],
            documents=["doc1", "doc2"],
            metadatas=[
                {"domain": "cardiology", "year": 2022},
                {"domain": "cardiology", "year": 2018},
            ],
        )
        result = self.col.query(
            query_texts=["doc"],
            n_results=5,
            where={
                "$and": [
                    {"domain": "cardiology"},
                    {"year": {"$gte": 2020}},
                ]
            },
        )
        self.assertEqual(len(result["ids"][0]), 1)
        self.assertEqual(result["ids"][0][0], "and1")

    def test_where_document_contains(self):
        self.col.add(
            ids=["wd1", "wd2"],
            documents=["MACE endpoint in cardiology RCT", "oncology outcomes"],
        )
        result = self.col.query(
            query_texts=["clinical trial"],
            n_results=5,
            where_document={"$contains": "MACE"},
        )
        self.assertEqual(result["ids"][0], ["wd1"])

    # ------------------------------------------------------------------
    #  get / update / delete
    # ------------------------------------------------------------------

    def test_get_by_ids(self):
        self.col.add(ids=["g1", "g2"], documents=["doc1", "doc2"])
        result = self.col.get(ids=["g1"])
        self.assertEqual(result["ids"], ["g1"])

    def test_get_all(self):
        self.col.add(ids=["all1", "all2", "all3"], documents=["a", "b", "c"])
        result = self.col.get()
        self.assertEqual(len(result["ids"]), 3)

    def test_get_limit_offset(self):
        self.col.add(ids=[f"lim{i}" for i in range(5)],
                     documents=[f"doc{i}" for i in range(5)])
        result = self.col.get(limit=2, offset=1)
        self.assertEqual(len(result["ids"]), 2)

    def test_get_by_ids_compat(self):
        self.col.add(ids=["gb1"], documents=["hello"])
        result = self.col.get_by_ids(["gb1"])
        self.assertIn("gb1", result["ids"])

    def test_update(self):
        self.col.add(ids=["upd1"], documents=["original text"])
        self.col.update(ids=["upd1"], documents=["new text"])
        result = self.col.get(ids=["upd1"], include=["documents"])
        self.assertEqual(result["documents"][0], "new text")

    def test_update_unknown_id_raises(self):
        with self.assertRaises(KeyError):
            self.col.update(ids=["nonexistent"])

    def test_update_by_ids_compat(self):
        self.col.add(ids=["ubi1"], documents=["old"])
        self.col.update_by_ids(ids=["ubi1"], documents=["new"])
        result = self.col.get(ids=["ubi1"], include=["documents"])
        self.assertEqual(result["documents"][0], "new")

    def test_delete_by_ids(self):
        self.col.add(ids=["del1", "del2"], documents=["a", "b"])
        self.col.delete(ids=["del1"])
        self.assertEqual(self.col.count(), 1)
        result = self.col.get(ids=["del2"])
        self.assertIn("del2", result["ids"])

    def test_delete_by_ids_compat(self):
        self.col.add(ids=["dbi1"], documents=["z"])
        self.col.delete_by_ids(["dbi1"])
        self.assertEqual(self.col.count(), 0)

    def test_delete_by_where(self):
        self.col.add(
            ids=["dw1", "dw2"],
            documents=["a", "b"],
            metadatas=[{"tag": "x"}, {"tag": "y"}],
        )
        self.col.delete(where={"tag": "x"})
        self.assertEqual(self.col.count(), 1)

    def test_delete_no_args_raises(self):
        with self.assertRaises(ValueError):
            self.col.delete()

    # ------------------------------------------------------------------
    #  modify / count / heartbeat
    # ------------------------------------------------------------------

    def test_modify_name(self):
        self.col.modify(name="renamed_col")
        self.assertEqual(self.col.name, "renamed_col")

    def test_modify_metadata(self):
        self.col.modify(metadata={"description": "test collection"})
        self.assertIn("description", self.col.metadata)

    def test_count_empty(self):
        self.assertEqual(self.col.count(), 0)

    def test_heartbeat(self):
        ts = self.client.heartbeat()
        self.assertIsInstance(ts, int)
        self.assertGreater(ts, 0)

    # ------------------------------------------------------------------
    #  Validation errors
    # ------------------------------------------------------------------

    def test_add_invalid_ids_raises(self):
        with self.assertRaises(ValueError):
            self.col.add(ids=[123], documents=["doc"])

    def test_add_mismatched_lengths_raises(self):
        with self.assertRaises(ValueError):
            self.col.add(ids=["a", "b"], documents=["only one"])


# ---------------------------------------------------------------------------
# Concrete test classes
# ---------------------------------------------------------------------------

class TestEphemeralClient(unittest.TestCase, _CollectionAPITests):
    def setUp(self):
        from medchroma import EphemeralClient
        self.client = EphemeralClient()
        self.col    = self.client.create_collection("test_col")

    def tearDown(self):
        self.client.reset()


class TestClientManagement(unittest.TestCase):
    def setUp(self):
        from medchroma import EphemeralClient
        self.client = EphemeralClient()

    def tearDown(self):
        try:
            self.client.reset()
        except Exception:
            pass

    def test_create_and_list(self):
        self.client.create_collection("col_a")
        self.client.create_collection("col_b")
        names = [c.name for c in self.client.list_collections()]
        self.assertIn("col_a", names)
        self.assertIn("col_b", names)

    def test_create_duplicate_raises(self):
        self.client.create_collection("dup")
        with self.assertRaises(ValueError):
            self.client.create_collection("dup")

    def test_get_or_create_existing(self):
        col1 = self.client.create_collection("gc")
        col2 = self.client.get_or_create_collection("gc")
        self.assertEqual(col1.name, col2.name)

    def test_get_nonexistent_raises(self):
        with self.assertRaises(ValueError):
            self.client.get_collection("no_such_col")

    def test_delete_collection(self):
        self.client.create_collection("to_delete")
        self.client.delete_collection("to_delete")
        names = [c.name for c in self.client.list_collections()]
        self.assertNotIn("to_delete", names)

    def test_delete_nonexistent_raises(self):
        with self.assertRaises(ValueError):
            self.client.delete_collection("ghost")

    def test_reset(self):
        self.client.create_collection("r1")
        self.client.create_collection("r2")
        self.client.reset()
        self.assertEqual(len(self.client.list_collections()), 0)


class TestDynamicIndexParams(unittest.TestCase):
    def setUp(self):
        from medchroma import EphemeralClient
        self.client = EphemeralClient()
        self.col    = self.client.create_collection("dynamic_test")

    def tearDown(self):
        self.client.reset()

    def test_add_with_clinical_trial_params(self):
        self.col.add(
            ids=["ct1"],
            documents=["RCT of metformin in type 2 diabetes"],
            metadatas=[{"article_type": "clinical_trial", "evidence_level": "II",
                        "domain": "endocrinology", "year": 2023}],
            dynamic_index_params={
                "article_type":      "clinical_trial",
                "evidence_level":    "II",
                "domain":            "endocrinology",
                "chunking_mode":     "adaptive",
                "embedding_strategy":"tfidf",
            },
        )
        self.assertEqual(self.col.count(), 1)

    def test_query_with_evidence_boost(self):
        self.col.add(
            ids=["ev1", "ev2"],
            documents=["systematic review evidence level I", "case report level IV"],
            metadatas=[
                {"evidence_level": "I", "year": 2023, "journal_impact": 35.0},
                {"evidence_level": "IV", "year": 2023, "journal_impact": 2.0},
            ],
        )
        result = self.col.query(
            query_texts=["high quality evidence"],
            n_results=2,
            dynamic_retrieval_params={
                "prioritize_high_evidence": True,
                "hybrid_weight": 0.5,
            },
        )
        self.assertEqual(len(result["ids"][0]), 2)
        # ev1 (level I) should be ranked first
        self.assertEqual(result["ids"][0][0], "ev1")

    def test_query_citation_expansion(self):
        self.col.add(
            ids=["seed", "cited"],
            documents=["main paper with citation context", "cited reference paper"],
            metadatas=[
                {"cites": ["cited"]},
                {},
            ],
            dynamic_index_params={"embedding_strategy": "tfidf"},
        )
        result = self.col.query(
            query_texts=["main paper"],
            n_results=5,
            dynamic_retrieval_params={"expand_citation_context": True, "citation_depth": 1},
        )
        # Both seed and its cited paper should appear
        self.assertIn("seed", result["ids"][0])


class TestCustomEmbeddingFunction(unittest.TestCase):
    def setUp(self):
        from medchroma import EphemeralClient
        from medchroma.embedding import HashEmbeddingFunction
        self.client = EphemeralClient()
        self.ef     = HashEmbeddingFunction(dim=128)
        self.col    = self.client.create_collection("hash_col", embedding_function=self.ef)

    def tearDown(self):
        self.client.reset()

    def test_hash_embedding_add_query(self):
        self.col.add(ids=["h1", "h2"], documents=["alpha beta", "gamma delta"])
        result = self.col.query(query_texts=["alpha"], n_results=2)
        self.assertEqual(len(result["ids"][0]), 2)

    def test_embedding_dim_consistency(self):
        from medchroma.embedding import HashEmbeddingFunction
        ef = HashEmbeddingFunction(dim=128)
        vecs = ef(["test document"])
        self.assertEqual(len(vecs[0]), 128)


class TestFilterEvaluation(unittest.TestCase):
    def test_eq_filter(self):
        from medchroma.utils import evaluate_where_filter
        self.assertTrue(evaluate_where_filter({"a": 1}, {"a": 1}))
        self.assertFalse(evaluate_where_filter({"a": 2}, {"a": 1}))

    def test_gt_filter(self):
        from medchroma.utils import evaluate_where_filter
        self.assertTrue(evaluate_where_filter({"year": 2022}, {"year": {"$gt": 2020}}))
        self.assertFalse(evaluate_where_filter({"year": 2019}, {"year": {"$gt": 2020}}))

    def test_in_filter(self):
        from medchroma.utils import evaluate_where_filter
        self.assertTrue(evaluate_where_filter({"level": "I"}, {"level": {"$in": ["I", "II"]}}))
        self.assertFalse(evaluate_where_filter({"level": "V"}, {"level": {"$in": ["I", "II"]}}))

    def test_and_filter(self):
        from medchroma.utils import evaluate_where_filter
        f = {"$and": [{"a": 1}, {"b": 2}]}
        self.assertTrue(evaluate_where_filter({"a": 1, "b": 2}, f))
        self.assertFalse(evaluate_where_filter({"a": 1, "b": 3}, f))

    def test_or_filter(self):
        from medchroma.utils import evaluate_where_filter
        f = {"$or": [{"a": 1}, {"b": 2}]}
        self.assertTrue(evaluate_where_filter({"a": 1, "b": 99}, f))
        self.assertFalse(evaluate_where_filter({"a": 5, "b": 5}, f))

    def test_where_document_contains(self):
        from medchroma.utils import evaluate_where_document_filter
        self.assertTrue(evaluate_where_document_filter("randomised controlled trial", {"$contains": "trial"}))
        self.assertFalse(evaluate_where_document_filter("case report", {"$contains": "trial"}))


class TestIndexEngine(unittest.TestCase):
    def test_flat_index_exact(self):
        from medchroma.index_engine import FlatIndex
        idx = FlatIndex()
        vecs = {f"v{i}": np.random.randn(64).astype(np.float32) for i in range(10)}
        for id_, vec in vecs.items():
            idx.add(id_, vec)
        self.assertEqual(len(idx), 10)
        results = idx.search(vecs["v0"], k=3)
        self.assertEqual(len(results), 3)
        # v0 itself must be the closest
        self.assertEqual(results[0][1], "v0")

    def test_hnsw_index(self):
        from medchroma.index_engine import HNSWIndex
        idx = HNSWIndex(M=4, ef_construction=50, ef_search=20)
        vecs = {}
        for i in range(30):
            vec = np.random.randn(32).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            vecs[f"h{i}"] = vec
            idx.add(f"h{i}", vec)
        self.assertEqual(len(idx), 30)
        q = vecs["h0"]
        results = idx.search(q, k=5)
        self.assertEqual(len(results), 5)
        # h0 should be in top results (it IS the query)
        ids_found = [id_ for _, id_ in results]
        self.assertIn("h0", ids_found)

    def test_hnsw_delete(self):
        from medchroma.index_engine import HNSWIndex
        idx = HNSWIndex()
        for i in range(10):
            vec = np.random.randn(16).astype(np.float32)
            idx.add(f"n{i}", vec)
        idx.delete("n0")
        self.assertEqual(len(idx), 9)
        results = idx.search(np.random.randn(16).astype(np.float32), k=5)
        self.assertTrue(all(id_ != "n0" for _, id_ in results))

    def test_ivf_index(self):
        from medchroma.index_engine import IVFIndex
        idx = IVFIndex(n_clusters=4, n_probe=2)
        for i in range(20):
            vec = np.random.randn(32).astype(np.float32)
            idx.add(f"i{i}", vec)
        results = idx.search(np.random.randn(32).astype(np.float32), k=5)
        self.assertEqual(len(results), 5)

    def test_index_router(self):
        from medchroma.index_engine import IndexRouter
        router = IndexRouter()
        for i in range(5):
            vec = np.random.randn(32).astype(np.float32)
            router.add(f"r{i}", vec, dynamic_params={"article_type": "clinical_trial"})
        results = router.search(np.random.randn(32).astype(np.float32), k=3)
        self.assertEqual(len(results), 3)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in (
        TestEphemeralClient,
        TestClientManagement,
        TestDynamicIndexParams,
        TestCustomEmbeddingFunction,
        TestFilterEvaluation,
        TestIndexEngine,
    ):
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
