"""Validation helpers for uploaded labeled-query batches."""

from __future__ import annotations

import csv
import io

MAX_BATCH_BYTES = 1_048_576
MAX_BATCH_QUERIES = 500
ALLOWED_INTENTS = {"exact-id", "conceptual", "relational", "custom"}


def parse_labeled_queries_csv(
    payload: bytes,
    valid_ids: set[str],
) -> dict[str, tuple[str, set[str]]]:
    if not payload:
        raise ValueError("The uploaded CSV is empty.")
    if len(payload) > MAX_BATCH_BYTES:
        raise ValueError("The uploaded CSV exceeds the 1 MB limit.")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("The uploaded CSV must be UTF-8 encoded.") from error

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV must include query and relevant_ids headers.")
    headers = [header.strip().lower() for header in reader.fieldnames]
    if len(headers) != len(set(headers)):
        raise ValueError("CSV headers must be unique.")
    if not {"query", "relevant_ids"}.issubset(headers):
        raise ValueError("CSV must include query and relevant_ids headers.")

    try:
        rows = list(enumerate(reader, start=2))
    except csv.Error as error:
        raise ValueError(f"Could not parse uploaded CSV: {error}") from error

    qrels: dict[str, tuple[str, set[str]]] = {}
    for row_number, row in rows:
        if None in row:
            raise ValueError(f"Row {row_number} has more values than the CSV header.")
        values = {
            key.strip().lower(): value
            for key, value in row.items()
            if key is not None
        }
        if not any((value or "").strip() for value in values.values()):
            continue
        query = (values.get("query") or "").strip()
        if not query:
            raise ValueError(f"Row {row_number} is missing a query.")
        if query in qrels:
            raise ValueError(f"Row {row_number} repeats the query '{query}'.")

        intent = (values.get("intent") or "custom").strip() or "custom"
        if intent not in ALLOWED_INTENTS:
            allowed = ", ".join(sorted(ALLOWED_INTENTS))
            raise ValueError(
                f"Row {row_number} has unsupported intent '{intent}'. Use: {allowed}."
            )
        relevant = {
            item.strip()
            for item in (values.get("relevant_ids") or "").split("|")
            if item.strip()
        }
        if not relevant:
            raise ValueError(f"Row {row_number} needs at least one relevant ID.")
        unknown = sorted(relevant - valid_ids)
        if unknown:
            raise ValueError(
                f"Row {row_number} contains unknown IDs: {', '.join(unknown)}."
            )
        qrels[query] = (intent, relevant)
        if len(qrels) > MAX_BATCH_QUERIES:
            raise ValueError(f"CSV may contain at most {MAX_BATCH_QUERIES} queries.")

    if not qrels:
        raise ValueError("CSV must contain at least one labeled query.")
    return qrels
