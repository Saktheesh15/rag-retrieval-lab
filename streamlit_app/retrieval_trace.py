"""Helpers for explaining ranked results and applied filters."""

from __future__ import annotations

import pandas as pd


def build_trace(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    score_column = "rrf_score" if "rrf_score" in frame else "score"
    columns = ["doc_id", "title", score_column]
    if method == "hybrid":
        columns.extend(
            column for column in frame.columns
            if column.startswith("rank_")
        )
    if "filter_reason" in frame:
        columns.append("filter_reason")
    trace = frame[[column for column in columns if column in frame]].copy()
    trace.insert(0, "result_rank", range(1, len(trace) + 1))
    return trace


def excluded_by_filters(
    candidates: pd.DataFrame,
    category: str | None,
    max_price: float | None,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()
    reasons = pd.Series("", index=candidates.index, dtype=object)
    if category and "category" in candidates:
        mismatch = candidates["category"] != category
        reasons.loc[mismatch] = f"Category does not match {category}"
    if max_price is not None:
        if "chunk_type" in candidates:
            policy = candidates["chunk_type"] == "policy"
            reasons.loc[policy] = reasons.loc[policy].apply(
                lambda reason: "; ".join(
                    part for part in (reason, "Policy excluded by price filter") if part
                )
            )
        if "price_inr" in candidates:
            prices = pd.to_numeric(candidates["price_inr"], errors="coerce")
            invalid_price = prices.isna()
            too_expensive = prices > max_price
            reasons.loc[invalid_price] = reasons.loc[invalid_price].apply(
                lambda reason: "; ".join(
                    part for part in (reason, "Price unavailable") if part
                )
            )
            reasons.loc[too_expensive] = reasons.loc[too_expensive].apply(
                lambda reason: "; ".join(
                    part for part in (reason, "Price exceeds maximum") if part
                )
            )
    excluded = reasons != ""
    result = candidates.loc[excluded].copy()
    result["filter_reason"] = reasons.loc[excluded]
    return result
