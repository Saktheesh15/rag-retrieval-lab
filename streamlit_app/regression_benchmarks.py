"""Comparison helpers for saved local retrieval benchmarks."""

from __future__ import annotations

import pandas as pd


def compare_ndcg(
    current: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    threshold: float,
) -> pd.DataFrame:
    if threshold < 0:
        raise ValueError("Regression threshold must not be negative.")
    rows = []
    for retriever in sorted(set(current) & set(baseline)):
        current_ndcg = float(current[retriever]["ndcg@5"])
        baseline_ndcg = float(baseline[retriever]["ndcg@5"])
        delta = round(current_ndcg - baseline_ndcg, 12)
        rows.append({
            "retriever": retriever,
            "baseline nDCG@5": baseline_ndcg,
            "current nDCG@5": current_ndcg,
            "change": round(delta, 6),
            "status": "Regression" if delta < -threshold else "No regression",
        })
    return pd.DataFrame(
        rows,
        columns=[
            "retriever", "baseline nDCG@5", "current nDCG@5", "change", "status",
        ],
    )
