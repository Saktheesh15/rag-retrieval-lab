"""Quality checks for user-managed document collections."""

from __future__ import annotations

from collections import Counter

import pandas as pd

SHORT_DOCUMENT_WORDS = 20
LONG_DOCUMENT_WORDS = 2000


def analyze_documents(documents: list[dict]) -> tuple[dict[str, int | float], pd.DataFrame]:
    content_counts = Counter(
        " ".join(str(item["text"]).casefold().split()) for item in documents
    )
    title_counts = Counter(
        str(item["title"]).strip().casefold() for item in documents
    )
    rows = []
    for item in documents:
        text = str(item["text"])
        title = str(item["title"]).strip()
        word_count = len(text.split())
        normalized = " ".join(text.casefold().split())
        issues = []
        if word_count < SHORT_DOCUMENT_WORDS:
            issues.append("Short document")
        if word_count > LONG_DOCUMENT_WORDS:
            issues.append("Very long document")
        if content_counts[normalized] > 1:
            issues.append("Duplicate content")
        if title_counts[title.casefold()] > 1:
            issues.append("Duplicate title")
        rows.append({
            "doc_id": item["doc_id"],
            "title": title,
            "characters": len(text),
            "words": word_count,
            "issues": ", ".join(issues) if issues else "None",
        })

    details = pd.DataFrame(
        rows, columns=["doc_id", "title", "characters", "words", "issues"]
    )
    word_counts = details["words"] if not details.empty else pd.Series(dtype=int)
    summary: dict[str, int | float] = {
        "documents": len(documents),
        "total_words": int(word_counts.sum()),
        "average_words": round(float(word_counts.mean()), 1) if len(word_counts) else 0,
        "short_documents": int((word_counts < SHORT_DOCUMENT_WORDS).sum()),
        "long_documents": int((word_counts > LONG_DOCUMENT_WORDS).sum()),
        "duplicate_documents": sum(
            count - 1 for count in content_counts.values() if count > 1
        ),
        "duplicate_titles": sum(
            count - 1 for count in title_counts.values() if count > 1
        ),
    }
    return summary, details
