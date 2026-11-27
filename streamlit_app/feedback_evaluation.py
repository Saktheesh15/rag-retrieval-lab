"""Evaluate retrievers against explicit relevant/irrelevant result judgments."""

from __future__ import annotations

import pandas as pd

import rag_core as rc


def _ranked_ids(engine, retriever: str, query: str, limit: int) -> list[str]:
    if retriever == "semantic":
        ids = rc.dense_rank_ids(engine, query, limit)
    elif retriever == "sparse":
        ids = rc.sparse_rank_ids(engine, query, limit)
    elif retriever == "graph":
        ids = rc.graph_rank_ids(engine, query, limit)
    elif retriever == "hybrid":
        ids = rc.hybrid_search(engine, query, k=limit)["doc_id"].tolist()
    else:
        raise ValueError(f"Unknown retriever: {retriever}.")
    return rc._dedupe_ordered([rc.doc_key(str(doc_id)) for doc_id in ids])


def evaluate_feedback(engine, feedback: list[dict], k: int = 5) -> pd.DataFrame:
    if k < 1:
        raise ValueError("Top-k must be greater than zero.")
    if not feedback:
        return pd.DataFrame()

    judgments_by_query: dict[str, dict[str, bool]] = {}
    for item in feedback:
        query = str(item["query"]).strip()
        doc_id = rc.doc_key(str(item["doc_id"]).strip())
        if query and doc_id:
            judgments_by_query.setdefault(query, {})[doc_id] = bool(item["relevant"])

    retrievers = ["sparse", "graph", "hybrid"]
    if engine.embedding_available:
        retrievers.insert(0, "semantic")

    rows = []
    for query, judgments in judgments_by_query.items():
        for retriever in retrievers:
            ranked = _ranked_ids(engine, retriever, query, max(50, k))
            judged = [doc_id for doc_id in ranked[:k] if doc_id in judgments]
            relevant_retrieved = sum(judgments[doc_id] for doc_id in judged)
            relevant_total = sum(judgments.values())
            rows.append({
                "retriever": retriever,
                "query": query,
                f"judged@{k}": len(judged),
                f"relevant@{k}": relevant_retrieved,
                f"irrelevant@{k}": len(judged) - relevant_retrieved,
                f"feedback_precision@{k}": (
                    relevant_retrieved / len(judged) if judged else None
                ),
                f"feedback_recall@{k}": (
                    relevant_retrieved / relevant_total if relevant_total else None
                ),
            })
    return pd.DataFrame(rows)
