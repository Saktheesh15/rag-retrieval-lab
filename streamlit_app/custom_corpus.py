"""Local parsing and chunk preparation for user-uploaded documents."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import rag_core as rc

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
MAX_DOCUMENTS_PER_FILE = 5000
MAX_DOCUMENT_CHARACTERS = 2_000_000
TEXT_FIELDS = ("text", "content", "body")
TITLE_FIELDS = ("title", "name", "filename")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "document"


def _record(file_stem: str, file_digest: str, index: int, title: str,
            text: str, metadata: dict) -> dict:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Document '{title}' contains no searchable text.")
    if len(cleaned) > MAX_DOCUMENT_CHARACTERS:
        raise ValueError(
            f"Document '{title}' exceeds the {MAX_DOCUMENT_CHARACTERS:,}-character limit."
        )
    return {
        "doc_id": f"{_slug(file_stem)}-{file_digest[:8]}-{index:04d}",
        "title": title.strip() or f"{file_stem} {index}",
        "text": cleaned,
        "metadata": metadata,
    }


def _value_for(item: dict, candidates: tuple[str, ...]) -> str | None:
    values = {str(key).lower(): value for key, value in item.items()}
    for candidate in candidates:
        value = values.get(candidate)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def parse_uploaded_document(filename: str, payload: bytes) -> list[dict]:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension or '(none)'}'. "
            f"Choose one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    stem = Path(filename).stem or "document"
    digest = hashlib.sha256(filename.encode("utf-8") + payload).hexdigest()

    if extension in {".txt", ".md"}:
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"'{filename}' must be UTF-8 encoded.") from error
        return [_record(stem, digest, 1, stem, text, {"source": filename})]

    try:
        decoded = payload.decode("utf-8-sig")
        if extension == ".csv":
            reader = csv.DictReader(io.StringIO(decoded))
            if not reader.fieldnames:
                raise ValueError("CSV file must include a header row.")
            objects = []
            for item in reader:
                if len(objects) == MAX_DOCUMENTS_PER_FILE:
                    raise ValueError(
                        f"CSV exceeds the {MAX_DOCUMENTS_PER_FILE:,}-row limit."
                    )
                objects.append(item)
        else:
            parsed = json.loads(decoded)
            objects = parsed.get("documents", parsed) if isinstance(parsed, dict) else parsed
            if isinstance(objects, dict):
                objects = [objects]
            if not isinstance(objects, list):
                raise ValueError("JSON must contain an object or a list of objects.")
            if len(objects) > MAX_DOCUMENTS_PER_FILE:
                raise ValueError(
                    f"JSON exceeds the {MAX_DOCUMENTS_PER_FILE:,}-document limit."
                )
    except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as error:
        raise ValueError(f"Could not parse '{filename}': {error}") from error

    records = []
    for index, item in enumerate(objects, start=1):
        if isinstance(item, str):
            title, text, metadata = f"{stem} {index}", item, {}
        elif isinstance(item, dict):
            title = _value_for(item, TITLE_FIELDS) or f"{stem} {index}"
            text = _value_for(item, TEXT_FIELDS)
            if text is None:
                text = " | ".join(
                    f"{key}: {value}" for key, value in item.items()
                    if value is not None and str(value).strip()
                )
            metadata = dict(item)
        else:
            text = json.dumps(item, ensure_ascii=False)
            title, metadata = f"{stem} {index}", {"source": filename}
        records.append(_record(stem, digest, index, title, text, metadata))

    if not records:
        raise ValueError(f"'{filename}' contains no rows or documents.")
    return records


def build_document_chunks(documents: list[dict], chunk_size: int, overlap: int) -> pd.DataFrame:
    rows = []
    for document in documents:
        rows.append({
            "doc_id": document["doc_id"],
            "chunk_type": "custom",
            "text": document["text"],
            "metadata": {
                "product_id": None,
                "title": document["title"],
                "category": "Custom documents",
                "price_inr": 0,
                **document.get("metadata", {}),
            },
            "category": "Custom documents",
            "price_inr": 0,
        })
    return rc.build_sliding_chunks(pd.DataFrame(rows), chunk_size, overlap)


def search_document_chunks(
    chunks: pd.DataFrame,
    query: str,
    method: str,
    k: int,
    bm25_index: rc.BM25Index | None = None,
    dense_vectors: np.ndarray | None = None,
) -> pd.DataFrame:
    if chunks.empty:
        return pd.DataFrame()
    if not query.strip():
        raise ValueError("Search query must not be empty.")
    if k < 1:
        raise ValueError("Result count must be at least one.")

    doc_ids = chunks["doc_id"].astype(str).tolist()
    ranked = None
    if method in {"BM25", "Hybrid"}:
        index = bm25_index or rc.BM25Index(chunks["text"].astype(str).tolist())
        sparse_scores = index.term_scores(query)["scores"]
        sparse_order = [
            position for position in np.argsort(-sparse_scores)
            if sparse_scores[position] > 0
        ][:50]
        sparse_ids = [doc_ids[int(position)] for position in sparse_order]
        if method == "BM25":
            ranked = pd.DataFrame([
                {"doc_id": doc_ids[int(position)], "score": float(sparse_scores[position])}
                for position in sparse_order[:k]
            ])

    if method in {"Dense", "Hybrid"}:
        if dense_vectors is None:
            raise ValueError(f"{method} search requires locally generated embeddings.")
        vectors = np.asarray(dense_vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedding rows must match the collection's chunk count.")
        query_vector = rc.embed_texts([query])[0]
        if query_vector.shape[0] != vectors.shape[1]:
            raise ValueError("Query and collection embeddings have different dimensions.")
        dense_scores = vectors @ query_vector
        dense_order = np.argsort(-dense_scores)[:50]
        dense_ids = [doc_ids[int(position)] for position in dense_order]
        if method == "Dense":
            ranked = pd.DataFrame([
                {"doc_id": doc_ids[int(position)], "score": float(dense_scores[position])}
                for position in dense_order[:k]
            ])
        else:
            ranked = rc.rrf_fuse(
                {"sparse": sparse_ids, "dense": dense_ids},
                top_k=k,
            )
    elif method != "BM25":
        raise ValueError(f"Unsupported custom-corpus retriever: {method}.")

    if ranked is None or ranked.empty:
        return pd.DataFrame()

    chunk_lookup = {
        str(row["doc_id"]): row
        for _, row in chunks.iterrows()
    }
    results = []
    for _, ranked_row in ranked.iterrows():
        doc_id = str(ranked_row["doc_id"])
        chunk = chunk_lookup[doc_id]
        metadata = chunk["metadata"]
        result = {
            "doc_id": doc_id,
            "product_id": chunk["source_doc_id"],
            "chunk_type": "custom",
            "title": metadata.get("title", chunk["source_doc_id"]),
            "text": chunk["text"],
            "category": "Custom documents",
            "price_inr": 0,
            "chunk": doc_id.rsplit(":", 1)[-1],
        }
        result.update({
            column: ranked_row[column]
            for column in ranked.columns
            if column != "doc_id"
        })
        results.append(result)
    return pd.DataFrame(results)
