import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
import rag_core as rc


class RetrievalFilterTests(unittest.TestCase):
    def setUp(self):
        self.chunks = pd.DataFrame([
            {
                "doc_id": "P1:desc", "chunk_type": "desc", "text": "laptop one",
                "category": "Laptops", "price_inr": 50000,
                "metadata": {"product_id": "P1", "category": "Laptops", "price_inr": 50000},
            },
            {
                "doc_id": "P2:desc", "chunk_type": "desc", "text": "laptop two",
                "category": "Laptops", "price_inr": 90000,
                "metadata": {"product_id": "P2", "category": "Laptops", "price_inr": 90000},
            },
            {
                "doc_id": "P3:desc", "chunk_type": "desc", "text": "charger",
                "category": "Chargers", "price_inr": 30000,
                "metadata": {"product_id": "P3", "category": "Chargers", "price_inr": 30000},
            },
            {
                "doc_id": "POL001:policy", "chunk_type": "policy", "text": "return policy",
                "category": "Policy", "price_inr": 0,
                "metadata": {"product_id": None, "category": "Policy", "price_inr": 0},
            },
        ])
        self.frame = self.chunks[["doc_id", "chunk_type", "text", "category"]].copy()
        self.state = SimpleNamespace(chunks=self.chunks, embedding_available=True)

    def test_category_and_price_filters_apply_to_every_retriever(self):
        all_ids = self.chunks["doc_id"].tolist()

        with (
            patch.object(rc, "semantic_search", return_value=self.frame),
            patch.object(rc, "bm25_search", return_value=self.frame),
            patch.object(rc, "graph_rank_ids", return_value=all_ids),
            patch.object(rc, "dense_rank_ids", return_value=all_ids),
            patch.object(rc, "sparse_rank_ids", return_value=all_ids),
            patch.object(rc, "policy_rank_ids", return_value=["POL001:policy"]),
            patch.object(rc, "enrich", side_effect=lambda state, frame, **kwargs: frame),
            patch.object(
                rc, "rrf_fuse",
                side_effect=lambda rankings, weights, top_k: pd.DataFrame({
                    "doc_id": rankings["dense"][:top_k],
                    "rrf_score": [1.0] * min(len(rankings["dense"]), top_k),
                }),
            ) as fuse,
        ):
            for method in ("semantic", "sparse", "graph", "hybrid"):
                with self.subTest(method=method):
                    result = rc.search(
                        self.state, method, "laptop", k=5,
                        category="Laptops", max_price=70000,
                    )
                    self.assertEqual(result["doc_id"].tolist(), ["P1:desc"])

            rankings = fuse.call_args.args[0]
            self.assertEqual(rankings["dense"], ["P1:desc"])
            self.assertEqual(rankings["sparse"], ["P1:desc"])
            self.assertNotIn("policy", rankings)


class ChunkingTests(unittest.TestCase):
    def test_sliding_chunks_respect_size_and_overlap(self):
        source = pd.DataFrame([{
            "doc_id": "P1:desc", "chunk_type": "desc", "text": "one two three four five six",
            "metadata": {"product_id": "P1"}, "category": "Laptops", "price_inr": 50000,
        }])

        result = rc.build_sliding_chunks(source, chunk_size=4, overlap=2)

        self.assertEqual(result["text"].tolist(), ["one two three four", "three four five six"])
        self.assertEqual(result["source_doc_id"].tolist(), ["P1:desc", "P1:desc"])

    def test_sliding_chunks_reject_invalid_overlap(self):
        with self.assertRaises(ValueError):
            rc.build_sliding_chunks(pd.DataFrame(), chunk_size=4, overlap=4)


class CustomEvaluationTests(unittest.TestCase):
    def test_evaluate_accepts_custom_relevance_labels(self):
        state = SimpleNamespace(qrels={})
        custom_qrels = {"query one": ("custom", {"P1"})}

        with patch.object(rc, "sparse_rank_ids", return_value=["P1:desc", "P2:desc"]):
            result = rc.evaluate(state, "sparse", qrels=custom_qrels)

        self.assertEqual(result.iloc[0]["query"], "query one")
        self.assertEqual(result.iloc[0]["hit@5"], 1.0)
        self.assertEqual(result.iloc[0]["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()
