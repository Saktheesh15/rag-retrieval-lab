"""Local chunking strategies and labeled-query comparisons."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

import rag_core as rc

STRATEGIES = ("Field-aware", "Sentence", "Paragraph", "Fixed window")
CHUNK_COLUMNS = [
    "doc_id", "source_doc_id", "chunk_type", "text", "metadata", "category", "price_inr",
]


def build_strategy_chunks(
    source_chunks: pd.DataFrame,
    strategy: str,
    window_size: int = 60,
    overlap: int = 10,
) -> pd.DataFrame:
    if strategy == "Field-aware":
        return source_chunks.copy()
    if strategy == "Fixed window":
        return rc.build_sliding_chunks(source_chunks, window_size, overlap)
    if strategy not in {"Sentence", "Paragraph"}:
        raise ValueError(f"Unknown chunking strategy: {strategy}.")

    rows = []
    suffix = strategy.lower()
    for _, row in source_chunks.iterrows():
        text = str(row["text"])
        if strategy == "Sentence":
            parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        else:
            parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
            if len(parts) == 1:
                sentences = [
                    part.strip()
                    for part in re.split(r"(?<=[.!?])\s+", text)
                    if part.strip()
                ]
                if len(sentences) > 1:
                    parts = []
                    paragraph = []
                    paragraph_words = 0
                    for sentence in sentences:
                        sentence_words = len(sentence.split())
                        if paragraph and paragraph_words + sentence_words > window_size:
                            parts.append(" ".join(paragraph))
                            paragraph = []
                            paragraph_words = 0
                        paragraph.append(sentence)
                        paragraph_words += sentence_words
                    if paragraph:
                        parts.append(" ".join(paragraph))
        for index, text in enumerate(parts, start=1):
            rows.append({
                "doc_id": f"{row['doc_id']}:{suffix}-{index}",
                "source_doc_id": row["doc_id"],
                "chunk_type": row["chunk_type"],
                "text": text,
                "metadata": row["metadata"],
                "category": row["category"],
                "price_inr": row.get("price_inr", 0),
            })
    return pd.DataFrame(rows, columns=CHUNK_COLUMNS)


def _metrics(ranked: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked[:k]
    matches = set(top) & relevant
    reciprocal_rank = next(
        (1.0 / position for position, item in enumerate(ranked, start=1)
         if item in relevant),
        0.0,
    )
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, item in enumerate(top, start=1)
        if item in relevant
    )
    ideal = sum(
        1.0 / math.log2(position + 1)
        for position in range(1, min(len(relevant), k) + 1)
    )
    return {
        f"hit@{k}": float(bool(matches)),
        f"precision@{k}": len(matches) / k,
        f"recall@{k}": len(matches) / len(relevant) if relevant else 0.0,
        "mrr": reciprocal_rank,
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
    }


def search_strategy(
    engine,
    chunks: pd.DataFrame,
    query: str,
    k: int = 5,
) -> pd.DataFrame:
    if chunks.empty or not query.strip():
        return pd.DataFrame()
    index = rc.BM25Index(chunks["text"].astype(str).tolist())
    scores = index.term_scores(query)["scores"]
    order = [position for position in np.argsort(-scores) if scores[position] > 0]
    if not rc.is_policy_query(query):
        order = [
            position for position in order
            if chunks.iloc[int(position)]["chunk_type"] != "policy"
        ]
    rows = []
    for position in order[:k]:
        chunk = chunks.iloc[int(position)]
        rows.append({
            "doc_id": chunk["doc_id"],
            "text": chunk["text"],
            "score": float(scores[position]),
        })
    return rc.enrich(engine, pd.DataFrame(rows))


def evaluate_strategies(
    source_chunks: pd.DataFrame,
    qrels: dict[str, tuple[str, set[str]]],
    window_size: int,
    overlap: int,
    k: int = 5,
) -> pd.DataFrame:
    rows = []
    for strategy in STRATEGIES:
        chunks = build_strategy_chunks(source_chunks, strategy, window_size, overlap)
        index = rc.BM25Index(chunks["text"].astype(str).tolist())
        for query, (intent, relevant) in qrels.items():
            scores = index.term_scores(query)["scores"]
            order = np.argsort(-scores)
            if not rc.is_policy_query(query):
                order = [
                    position for position in order
                    if chunks.iloc[int(position)]["chunk_type"] != "policy"
                ]
            ranked = rc._dedupe_ordered([
                rc.doc_key(str(chunks.iloc[int(position)]["doc_id"]))
                for position in order[:50]
            ])
            rows.append({
                "strategy": strategy,
                "query": query,
                "intent": intent,
                **_metrics(ranked, relevant, k),
            })
    return pd.DataFrame(rows)
