import json
import os
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit_app"))
import batch_evaluation as be
import chunking_strategies as cs
import custom_corpus as cc
import corpus_health as ch
import experiment_export
import feedback_evaluation as fe
import graph_queries as gq
import rag_core as rc
import regression_benchmarks as rb
import retrieval_trace as rt
from local_store import LocalStore


class LocalStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = LocalStore(Path(self.temp_dir.name) / "local.sqlite3")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_collection_round_trip_replace_and_delete(self):
        documents = [{
            "doc_id": "guide-1",
            "title": "Guide",
            "text": "Local content",
            "metadata": {"source": "guide.txt"},
        }]
        self.store.save_collection("help", documents)
        self.assertEqual(self.store.load_documents("help"), documents)
        with self.assertRaises(ValueError):
            self.store.save_collection("help", documents)

        updated = [{**documents[0], "text": "Updated content"}]
        self.store.save_collection("help", updated, replace=True)
        self.assertEqual(self.store.load_documents("help"), updated)
        self.store.delete_collection("help")
        self.assertEqual(self.store.list_collections(), [])

    def test_custom_labels_and_relations_persist(self):
        labels = {"query": ("custom", {"P1", "P2"})}
        self.store.save_custom_qrels(labels)
        self.assertEqual(self.store.load_custom_qrels(), labels)

        self.store.save_custom_relation("P1", "P2", "COMPATIBLE_WITH", 0.7)
        edge = self.store.list_custom_relations()[0]
        self.assertEqual(edge, {
            "source": "P1", "target": "P2",
            "relation": "COMPATIBLE_WITH", "weight": 0.7,
        })
        self.store.delete_custom_relation("P1", "P2", "COMPATIBLE_WITH")
        self.assertEqual(self.store.list_custom_relations(), [])
        with self.assertRaises(ValueError):
            self.store.save_custom_relation("P1", "P2", "COMPATIBLE_WITH", 0)

    def test_experiment_history_round_trips_and_rejects_empty_names(self):
        archive = b"saved archive"
        with self.assertRaises(ValueError):
            self.store.save_experiment("  ", {"query": "q"}, archive)

        experiment_id = self.store.save_experiment(
            "  first run  ", {"query": "laptop"}, archive
        )

        self.assertEqual(self.store.list_experiments()[0]["name"], "first run")
        loaded = self.store.load_experiment(experiment_id)
        self.assertEqual(loaded["settings"], {"query": "laptop"})
        self.assertEqual(loaded["archive"], archive)
        self.store.delete_experiment(experiment_id)
        self.assertEqual(self.store.list_experiments(), [])
        with self.assertRaises(KeyError):
            self.store.load_experiment(experiment_id)

    def test_feedback_and_regression_benchmarks_round_trip(self):
        self.store.save_result_feedback(" camera ", " P1:desc ", True, "sparse")
        self.store.save_result_feedback("camera", "P2:desc", False, "hybrid")
        self.assertEqual(
            self.store.load_feedback_qrels(),
            {"camera": ("custom", {"P1"})},
        )
        self.assertFalse(self.store.get_result_feedback("camera", "P2:desc")["relevant"])

        benchmark_id = self.store.save_benchmark(
            "baseline", {"corpus_hash": "abc"}, {"sparse": {"ndcg@5": 0.8}}
        )
        loaded = self.store.load_benchmark(benchmark_id)
        self.assertEqual(loaded["metadata"], {"corpus_hash": "abc"})
        self.assertEqual(loaded["metrics"]["sparse"]["ndcg@5"], 0.8)

    def test_backup_restore_and_invalid_backup_preserves_current_data(self):
        original = [{
            "doc_id": "original", "title": "Original", "text": "old",
            "metadata": {},
        }]
        self.store.save_collection("docs", original)
        backup = self.store.create_backup()
        self.store.save_collection(
            "newer", [{"doc_id": "new", "title": "New", "text": "new", "metadata": {}}]
        )

        self.store.restore_backup(backup)

        self.assertEqual(self.store.load_documents("docs"), original)
        self.assertEqual([item["name"] for item in self.store.list_collections()], ["docs"])
        with self.assertRaises(ValueError):
            self.store.restore_backup(b"not a sqlite database")
        self.assertEqual(self.store.load_documents("docs"), original)

        malformed_path = Path(self.temp_dir.name) / "malformed.sqlite3"
        connection = sqlite3.connect(malformed_path)
        try:
            for table in (
                "collections", "documents", "custom_qrels", "custom_relations",
                "experiments", "result_feedback", "regression_benchmarks",
            ):
                connection.execute(f"CREATE TABLE {table}(unexpected TEXT)")
            connection.execute("PRAGMA user_version = 1")
        finally:
            connection.close()
        with self.assertRaisesRegex(ValueError, "missing required"):
            self.store.restore_backup(malformed_path.read_bytes())
        self.assertEqual(self.store.load_documents("docs"), original)


class CustomCorpusTests(unittest.TestCase):
    def test_parses_text_csv_and_json_documents(self):
        text = cc.parse_uploaded_document("guide.txt", b"Keep the manual nearby.")
        csv_docs = cc.parse_uploaded_document(
            "faq.csv", b"title,content\nReturns,Keep the receipt."
        )
        json_docs = cc.parse_uploaded_document(
            "policies.json",
            b'{"documents":[{"title":"Warranty","text":"Coverage lasts one year."}]}',
        )

        self.assertEqual(text[0]["text"], "Keep the manual nearby.")
        self.assertEqual(csv_docs[0]["title"], "Returns")
        self.assertEqual(json_docs[0]["text"], "Coverage lasts one year.")
        with self.assertRaises(ValueError):
            cc.parse_uploaded_document("empty.txt", b"  ")

    def test_builds_chunks_with_document_provenance(self):
        documents = cc.parse_uploaded_document("guide.txt", b"one two three four five")

        chunks = cc.build_document_chunks(documents, chunk_size=3, overlap=1)

        self.assertEqual(chunks["text"].tolist(), ["one two three", "three four five"])
        self.assertTrue(chunks["source_doc_id"].str.startswith(documents[0]["doc_id"]).all())

    def test_bm25_dense_and_hybrid_search_rank_custom_chunks(self):
        documents = (
            cc.parse_uploaded_document("fruit.txt", b"red apple")
            + cc.parse_uploaded_document("vehicle.txt", b"blue car")
        )
        chunks = cc.build_document_chunks(documents, chunk_size=10, overlap=0)
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")

        sparse = cc.search_document_chunks(chunks, "blue", "BM25", 2)
        self.assertEqual(sparse.iloc[0]["title"], "vehicle")

        with patch.object(rc, "embed_texts", return_value=np.array([[0.0, 1.0]])):
            dense = cc.search_document_chunks(
                chunks, "vehicle", "Dense", 2, dense_vectors=vectors
            )
            hybrid = cc.search_document_chunks(
                chunks, "blue", "Hybrid", 2, dense_vectors=vectors
            )

        self.assertEqual(dense.iloc[0]["title"], "vehicle")
        self.assertEqual(hybrid.iloc[0]["title"], "vehicle")
        with self.assertRaises(ValueError):
            cc.search_document_chunks(chunks, "blue", "Dense", 2)


class BatchEvaluationTests(unittest.TestCase):
    def test_parses_labeled_queries_and_rejects_unknown_ids(self):
        payload = (
            b"query,intent,relevant_ids\n"
            b'"find, the camera",conceptual,P1|P2\n'
        )

        qrels = be.parse_labeled_queries_csv(payload, {"P1", "P2"})

        self.assertEqual(qrels, {"find, the camera": ("conceptual", {"P1", "P2"})})
        with self.assertRaisesRegex(ValueError, "unknown IDs"):
            be.parse_labeled_queries_csv(
                b"query,relevant_ids\nfind camera,P9\n", {"P1", "P2"}
            )

    def test_rejects_duplicate_or_empty_labeled_queries(self):
        with self.assertRaisesRegex(ValueError, "repeats"):
            be.parse_labeled_queries_csv(
                b"query,relevant_ids\ncamera,P1\ncamera,P2\n", {"P1", "P2"}
            )
        with self.assertRaisesRegex(ValueError, "at least one relevant ID"):
            be.parse_labeled_queries_csv(
                b"query,relevant_ids\ncamera,\n", {"P1", "P2"}
            )


class GraphValidationTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.MultiDiGraph()
        self.graph.add_node("P1", kind="product")
        self.graph.add_node("P2", kind="product")
        self.graph.add_node("P3", kind="product")
        self.graph.add_node("P4", kind="product")
        self.graph.add_node("CAT:Audio", kind="category")
        self.graph.add_edge("P1", "P2", key="SUCCESSOR_OF", relation="SUCCESSOR_OF")
        self.graph.add_edge("P2", "P3", key="SUCCESSOR_OF", relation="SUCCESSOR_OF")

    def test_rejects_bad_endpoints_duplicates_and_successor_cycles(self):
        self.assertIsNotNone(rc.validate_graph_relation(
            self.graph, "P1", "CAT:Audio", "COMPATIBLE_WITH"
        ))
        self.assertIsNotNone(rc.validate_graph_relation(
            self.graph, "P1", "P2", "SUCCESSOR_OF"
        ))
        self.assertIsNotNone(rc.validate_graph_relation(
            self.graph, "P3", "P1", "SUCCESSOR_OF"
        ))
        self.graph.add_edge(
            "P3", "P1", key="COMPATIBLE_WITH", relation="COMPATIBLE_WITH"
        )
        self.assertIsNone(rc.validate_graph_relation(
            self.graph, "P1", "P3", "SUCCESSOR_OF"
        ))
        self.assertIsNotNone(rc.validate_graph_relation(
            self.graph, "P1", "P3", "COMPATIBLE_WITH"
        ))
        self.assertIsNone(rc.validate_graph_relation(
            self.graph, "P1", "P4", "SUCCESSOR_OF"
        ))

    def test_custom_relation_is_added_to_graph_and_store(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = LocalStore(Path(temp_dir) / "graph.sqlite3")
            state = SimpleNamespace(graph=self.graph, store=store)

            rc.add_custom_relation(state, "P1", "P3", "COMPATIBLE_WITH", 0.6)

            self.assertTrue(self.graph["P1"]["P3"]["COMPATIBLE_WITH"]["custom"])
            self.assertEqual(len(store.list_custom_relations()), 1)
            rc.delete_custom_relation(state, "P1", "P3", "COMPATIBLE_WITH")
            self.assertFalse(self.graph.has_edge("P1", "P3"))
            self.assertEqual(store.list_custom_relations(), [])


class GraphTraversalTests(unittest.TestCase):
    def setUp(self):
        graph = nx.MultiDiGraph()
        graph.add_node("P1", kind="product", category="Phones")
        graph.add_node("P2", kind="product", category="Accessories")
        graph.add_node("CAT:Phones", kind="category", label="Phones")
        graph.add_node("BRAND:Acme", kind="brand", label="Acme")
        graph.add_node("SUP:VendorA", kind="supplier", label="Vendor A")
        graph.add_edge("P1", "P2", key="SHARES_MOUNT_WITH",
                       relation="SHARES_MOUNT_WITH")
        graph.add_edge("P1", "CAT:Phones", key="IN_CATEGORY", relation="IN_CATEGORY")
        graph.add_edge("P1", "BRAND:Acme", key="MANUFACTURED_BY",
                       relation="MANUFACTURED_BY")
        graph.add_edge("BRAND:Acme", "SUP:VendorA", key="SUPPLIED_BY",
                       relation="SUPPLIED_BY")
        self.state = SimpleNamespace(
            graph=graph,
            product_lookup=[("P1", "modelx", "sku001")],
            brand_lookup=[("BRAND:Acme", "acme")],
            category_lookup=[("CAT:Phones", "phones")],
            supplier_lookup=[("SUP:VendorA", "vendora")],
        )

    def test_graph_queries_traverse_each_editable_relation_family(self):
        self.assertEqual(
            rc.graph_rank_ids(self.state, "accessories compatible with Model X"),
            ["P2:desc"],
        )
        self.assertEqual(
            rc.graph_rank_ids(self.state, "products made by Acme"),
            ["P1:desc"],
        )
        self.assertEqual(
            rc.graph_rank_ids(self.state, "products supplied by Vendor A"),
            ["P1:desc"],
        )
        self.assertEqual(
            rc.graph_rank_ids(self.state, "products in Phones category"),
            ["P1:desc"],
        )

    def test_multi_hop_query_follows_relation_sequences_and_caps_paths(self):
        results, truncated = gq.run_multi_hop_query(
            self.state.graph, "P1", ["SHARES_MOUNT_WITH"], direction="out"
        )
        self.assertEqual(results["node_id"].tolist(), ["P2"])
        self.assertFalse(truncated)

        results, _ = gq.run_multi_hop_query(
            self.state.graph, "P2", ["SHARES_MOUNT_WITH"], direction="in"
        )
        self.assertEqual(results["node_id"].tolist(), ["P1"])
        with self.assertRaises(ValueError):
            gq.run_multi_hop_query(
                self.state.graph, "missing", ["SHARES_MOUNT_WITH"]
            )

        self.state.graph.add_node("P4", kind="product", label="Four")
        self.state.graph.add_node("P5", kind="product", label="Five")
        self.state.graph.add_edge(
            "P1", "P4", key="SHARES_MOUNT_WITH", relation="SHARES_MOUNT_WITH"
        )
        self.state.graph.add_edge(
            "P1", "P5", key="SHARES_MOUNT_WITH", relation="SHARES_MOUNT_WITH"
        )
        limited, truncated = gq.run_multi_hop_query(
            self.state.graph, "P1", ["SHARES_MOUNT_WITH"],
            direction="out", max_paths=1,
        )
        self.assertEqual(len(limited), 1)
        self.assertTrue(truncated)

    def test_graph_coverage_lists_missing_product_relations(self):
        products = pd.DataFrame([
            {"product_id": "P1", "title": "One", "category": "Phones"},
            {"product_id": "P4", "title": "Four", "category": "Phones"},
        ])
        self.state.graph.add_edge(
            "P1", "P2", key="SUCCESSOR_OF", relation="SUCCESSOR_OF"
        )

        product_gaps, category_gaps = gq.graph_coverage(products, self.state.graph)

        p1_gap = product_gaps.set_index("product_id").loc["P1", "missing relations"]
        p4_gap = product_gaps.set_index("product_id").loc["P4", "missing relations"]
        self.assertIn("COMPATIBLE_WITH", p1_gap)
        self.assertNotIn("SUCCESSOR_OF", p1_gap)
        self.assertIn("COMPATIBLE_WITH", p4_gap)
        self.assertIn("SUCCESSOR_OF", p4_gap)
        self.assertEqual(category_gaps["category node"].tolist(), ["CAT:Phones"])


class QualityAndChunkingTests(unittest.TestCase):
    def test_corpus_health_flags_short_and_duplicate_documents(self):
        documents = [
            {"doc_id": "1", "title": "Guide", "text": "one two three"},
            {"doc_id": "2", "title": "guide", "text": "one   two three"},
            {"doc_id": "3", "title": "Long", "text": "word " * 2001},
        ]

        summary, details = ch.analyze_documents(documents)

        self.assertEqual(summary["short_documents"], 2)
        self.assertEqual(summary["duplicate_documents"], 1)
        self.assertEqual(summary["duplicate_titles"], 1)
        self.assertEqual(summary["long_documents"], 1)
        self.assertIn("Duplicate content", details.loc[0, "issues"])

    def test_chunk_strategies_keep_source_provenance_and_compare_labels(self):
        source = pd.DataFrame([{
            "doc_id": "P1:desc",
            "chunk_type": "desc",
            "text": "Alpha one. Beta two.\n\nGamma three.",
            "metadata": {"product_id": "P1"},
            "category": "Test",
            "price_inr": 1,
        }])

        sentence = cs.build_strategy_chunks(source, "Sentence")
        paragraph = cs.build_strategy_chunks(source, "Paragraph")
        fixed = cs.build_strategy_chunks(source, "Fixed window", 3, 1)
        metrics = cs.evaluate_strategies(
            source, {"alpha": ("custom", {"P1"})}, 3, 1
        )

        self.assertEqual(len(sentence), 3)
        self.assertEqual(len(paragraph), 2)
        self.assertTrue(sentence["source_doc_id"].eq("P1:desc").all())
        self.assertGreater(len(fixed), 1)
        self.assertEqual(set(metrics["strategy"]), set(cs.STRATEGIES))

    def test_retrieval_trace_and_filter_exclusions_preserve_ranking(self):
        candidates = pd.DataFrame([
            {
                "doc_id": "P1:desc", "title": "Audio item", "rrf_score": 0.9,
                "rank_sparse": 1, "category": "Audio", "price_inr": 50,
                "chunk_type": "desc",
            },
            {
                "doc_id": "P2:desc", "title": "Phone", "rrf_score": 0.8,
                "rank_sparse": 2, "category": "Phones", "price_inr": 70,
                "chunk_type": "desc",
            },
            {
                "doc_id": "POL1:policy", "title": "Returns", "rrf_score": 0.7,
                "rank_sparse": 3, "category": "Policy", "price_inr": 0,
                "chunk_type": "policy",
            },
        ])

        trace = rt.build_trace(candidates, "hybrid")
        excluded = rt.excluded_by_filters(candidates, "Audio", max_price=60)

        self.assertEqual(trace["result_rank"].tolist(), [1, 2, 3])
        self.assertIn("rank_sparse", trace.columns)
        self.assertEqual(excluded["doc_id"].tolist(), ["P2:desc", "POL1:policy"])
        self.assertIn("Category does not match Audio", excluded.iloc[0]["filter_reason"])
        self.assertIn("Policy excluded by price filter", excluded.iloc[1]["filter_reason"])

    def test_feedback_metrics_use_explicit_positive_and_negative_judgments(self):
        engine = SimpleNamespace(embedding_available=False)
        feedback = [
            {"query": "camera", "doc_id": "P1", "relevant": True},
            {"query": "camera", "doc_id": "P2", "relevant": False},
        ]
        with (
            patch.object(rc, "sparse_rank_ids", return_value=["P1:desc", "P2:desc"]),
            patch.object(rc, "graph_rank_ids", return_value=["P2:desc", "P1:desc"]),
            patch.object(
                rc, "hybrid_search",
                return_value=pd.DataFrame({"doc_id": ["P1:desc", "P2:desc"]}),
            ),
        ):
            result = fe.evaluate_feedback(engine, feedback, k=2)

        sparse = result.set_index("retriever").loc["sparse"]
        graph = result.set_index("retriever").loc["graph"]
        self.assertEqual(sparse["feedback_precision@2"], 0.5)
        self.assertEqual(sparse["feedback_recall@2"], 1.0)
        self.assertEqual(graph["irrelevant@2"], 1)

    def test_regression_threshold_flags_only_drops_beyond_limit(self):
        baseline = {"sparse": {"ndcg@5": 0.8}}
        current = {"sparse": {"ndcg@5": 0.74}}
        comparison = rb.compare_ndcg(current, baseline, threshold=0.05)
        self.assertEqual(comparison.iloc[0]["status"], "Regression")
        at_threshold = rb.compare_ndcg(
            {"sparse": {"ndcg@5": 0.75}}, baseline, threshold=0.05
        )
        self.assertEqual(at_threshold.iloc[0]["status"], "No regression")


class OfflineAndExportTests(unittest.TestCase):
    def test_engine_keeps_sparse_and_graph_search_available_offline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.dict(os.environ, {"RAG_OFFLINE": "1"}),
                patch.object(
                    rc, "LocalStore",
                    side_effect=lambda: LocalStore(Path(temp_dir) / "offline.sqlite3"),
                ),
            ):
                engine = rc.Engine()

            self.assertFalse(engine.embedding_available)
            self.assertEqual(engine.embedding_info["source"], "offline")
            self.assertGreater(len(rc.search(engine, "sparse", "Sony WH-1000XM4")), 0)
            self.assertGreater(len(rc.evaluate_all(engine)), 0)
            answer = rc.extractive_answer(engine, "what replaced the Sony WH-1000XM4")
            self.assertIn("abstained", answer)
            with self.assertRaises(RuntimeError):
                rc.search(engine, "semantic", "Sony WH-1000XM4")

            product_ids = engine.products["product_id"].tolist()
            source, target = next(
                (left, right)
                for left in product_ids
                for right in product_ids
                if rc.validate_graph_relation(
                    engine.graph, left, right, "COMPATIBLE_WITH"
                ) is None
            )
            engine.store.save_custom_relation(source, target, "COMPATIBLE_WITH")
            with (
                patch.dict(os.environ, {"RAG_OFFLINE": "1"}),
                patch.object(
                    rc, "LocalStore",
                    side_effect=lambda: LocalStore(Path(temp_dir) / "offline.sqlite3"),
                ),
            ):
                reloaded = rc.Engine()
            self.assertTrue(
                reloaded.graph[source][target]["COMPATIBLE_WITH"]["custom"]
            )
            self.assertEqual(engine.qrels, reloaded.qrels)
    def test_missing_embedder_falls_back_to_local_retrieval(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.dict(os.environ, {"RAG_OFFLINE": ""}),
                patch.object(rc, "get_embedder", side_effect=ImportError("model unavailable")),
                patch.object(
                    rc, "LocalStore",
                    side_effect=lambda: LocalStore(Path(temp_dir) / "fallback.sqlite3"),
                ),
            ):
                engine = rc.Engine()

            self.assertFalse(engine.embedding_available)
            self.assertIn("ImportError", engine.embedding_error)
            self.assertGreater(len(rc.search(engine, "sparse", "Sony WH-1000XM4")), 0)

    def test_experiment_archive_contains_each_retriever_and_settings(self):
        frames = {
            "sparse": pd.DataFrame([{"doc_id": "P1:desc", "score": 1.0}]),
            "hybrid": pd.DataFrame(columns=["doc_id", "rrf_score"]),
        }
        archive_bytes = experiment_export.build_experiment_archive(
            frames, {"query": "laptop", "top_k": 5}
        )

        with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"sparse_results.csv", "hybrid_results.csv", "experiment.json"},
            )
            manifest = json.loads(archive.read("experiment.json"))
            self.assertEqual(manifest["settings"]["query"], "laptop")
            self.assertEqual(manifest["results"][0]["row_count"], 1)
            self.assertIn("doc_id,score", archive.read("sparse_results.csv").decode("utf-8"))

    def test_experiment_archive_can_be_reopened_for_comparison(self):
        expected = {"sparse": pd.DataFrame([{"doc_id": "P1:desc", "score": 1.0}])}
        archive_bytes = experiment_export.build_experiment_archive(
            expected, {"query": "laptop", "top_k": 5}
        )

        manifest, results = experiment_export.read_experiment_archive(archive_bytes)

        self.assertEqual(manifest["settings"]["query"], "laptop")
        pd.testing.assert_frame_equal(results["sparse"], expected["sparse"])
        with self.assertRaises(ValueError):
            experiment_export.read_experiment_archive(b"not a zip")


if __name__ == "__main__":
    unittest.main()
