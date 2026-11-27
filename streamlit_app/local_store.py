"""SQLite persistence for user-created lab data."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "rag_lab_local.sqlite3"
MAX_BACKUP_BYTES = 50 * 1024 * 1024


class LocalStore:
    def __init__(self, path: Path = DEFAULT_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    name TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS documents (
                    collection_name TEXT NOT NULL REFERENCES collections(name) ON DELETE CASCADE,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (collection_name, doc_id)
                );
                CREATE TABLE IF NOT EXISTS custom_qrels (
                    query TEXT PRIMARY KEY,
                    intent TEXT NOT NULL,
                    relevant_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS custom_relations (
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    PRIMARY KEY (source, target, relation)
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    settings_json TEXT NOT NULL,
                    archive BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS result_feedback (
                    query TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    relevant INTEGER NOT NULL CHECK (relevant IN (0, 1)),
                    retriever TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (query, doc_id)
                );
                CREATE TABLE IF NOT EXISTS regression_benchmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    metadata_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );
                """
            )
            connection.execute("PRAGMA user_version = 1")

    def list_collections(self) -> list[dict[str, str]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT c.name, c.created_at, COUNT(d.doc_id) AS document_count "
                "FROM collections c LEFT JOIN documents d ON d.collection_name = c.name "
                "GROUP BY c.name, c.created_at ORDER BY c.name"
            ).fetchall()
        return [dict(row) for row in rows]

    def save_collection(self, name: str, documents: list[dict],
                        replace: bool = False) -> None:
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Collection name must not be empty.")
        if not documents:
            raise ValueError("A collection must contain at least one document.")
        document_ids = [item["doc_id"] for item in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("A collection cannot contain duplicate document IDs.")

        with self._connection() as connection:
            existing = connection.execute(
                "SELECT 1 FROM collections WHERE name = ?", (normalized_name,)
            ).fetchone()
            if existing and not replace:
                raise ValueError(
                    f"Collection '{normalized_name}' already exists. "
                    "Choose a different name or enable replace."
                )
            if existing:
                connection.execute(
                    "DELETE FROM documents WHERE collection_name = ?", (normalized_name,)
                )
            else:
                connection.execute(
                    "INSERT INTO collections(name) VALUES (?)", (normalized_name,)
                )
            connection.executemany(
                "INSERT INTO documents(collection_name, doc_id, title, text, metadata_json) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (normalized_name, item["doc_id"], item["title"], item["text"],
                     json.dumps(item.get("metadata", {}), ensure_ascii=False))
                    for item in documents
                ],
            )

    def load_documents(self, collection_name: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT doc_id, title, text, metadata_json FROM documents "
                "WHERE collection_name = ? ORDER BY doc_id",
                (collection_name,),
            ).fetchall()
        return [
            {"doc_id": row["doc_id"], "title": row["title"], "text": row["text"],
             "metadata": json.loads(row["metadata_json"])}
            for row in rows
        ]

    def delete_collection(self, name: str) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM collections WHERE name = ?", (name,))

    def load_custom_qrels(self) -> dict[str, tuple[str, set[str]]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT query, intent, relevant_json FROM custom_qrels ORDER BY query"
            ).fetchall()
        return {
            row["query"]: (row["intent"], set(json.loads(row["relevant_json"])))
            for row in rows
        }

    def save_custom_qrels(self, qrels: dict[str, tuple[str, set[str]]]) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM custom_qrels")
            connection.executemany(
                "INSERT INTO custom_qrels(query, intent, relevant_json) VALUES (?, ?, ?)",
                [
                    (query, intent, json.dumps(sorted(relevant)))
                    for query, (intent, relevant) in qrels.items()
                ],
            )

    def list_custom_relations(self) -> list[dict[str, str | float]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT source, target, relation, weight FROM custom_relations "
                "ORDER BY relation, source, target"
            ).fetchall()
        return [dict(row) for row in rows]

    def save_custom_relation(self, source: str, target: str,
                             relation: str, weight: float = 1.0) -> None:
        if not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError("Relation weight must be greater than zero and at most one.")
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO custom_relations(source, target, relation, weight) "
                "VALUES (?, ?, ?, ?)",
                (source, target, relation, weight),
            )

    def delete_custom_relation(self, source: str, target: str, relation: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM custom_relations WHERE source = ? AND target = ? AND relation = ?",
                (source, target, relation),
            )

    def save_experiment(self, name: str, settings: dict, archive: bytes) -> int:
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Experiment name must not be empty.")
        if not archive:
            raise ValueError("Experiment archive must not be empty.")
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO experiments(name, settings_json, archive) VALUES (?, ?, ?)",
                (normalized_name, json.dumps(settings, ensure_ascii=False), archive),
            )
            return int(cursor.lastrowid)

    def list_experiments(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, name, created_at, settings_json FROM experiments "
                "ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [
            {"id": row["id"], "name": row["name"], "created_at": row["created_at"],
             "settings": json.loads(row["settings_json"])}
            for row in rows
        ]

    def load_experiment(self, experiment_id: int) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, name, created_at, settings_json, archive "
                "FROM experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Experiment {experiment_id} does not exist.")
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "settings": json.loads(row["settings_json"]),
            "archive": bytes(row["archive"]),
        }

    def delete_experiment(self, experiment_id: int) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))

    def save_result_feedback(
        self,
        query: str,
        doc_id: str,
        relevant: bool,
        retriever: str,
    ) -> None:
        normalized_query = query.strip()
        normalized_doc_id = doc_id.strip()
        if not normalized_query or not normalized_doc_id:
            raise ValueError("Feedback needs a query and document ID.")
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO result_feedback(query, doc_id, relevant, retriever) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(query, doc_id) DO UPDATE SET "
                "relevant = excluded.relevant, retriever = excluded.retriever, "
                "updated_at = CURRENT_TIMESTAMP",
                (normalized_query, normalized_doc_id, int(relevant), retriever),
            )

    def get_result_feedback(self, query: str, doc_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT query, doc_id, relevant, retriever, updated_at "
                "FROM result_feedback WHERE query = ? AND doc_id = ?",
                (query.strip(), doc_id.strip()),
            ).fetchone()
        if row is None:
            return None
        feedback = dict(row)
        feedback["relevant"] = bool(feedback["relevant"])
        return feedback

    def list_result_feedback(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT query, doc_id, relevant, retriever, updated_at "
                "FROM result_feedback ORDER BY updated_at DESC, query, doc_id"
            ).fetchall()
        feedback = [dict(row) for row in rows]
        for item in feedback:
            item["relevant"] = bool(item["relevant"])
        return feedback

    def load_feedback_qrels(self) -> dict[str, tuple[str, set[str]]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT query, doc_id FROM result_feedback "
                "WHERE relevant = 1 ORDER BY query, doc_id"
            ).fetchall()
        qrels: dict[str, tuple[str, set[str]]] = {}
        for row in rows:
            qrels.setdefault(row["query"], ("custom", set()))[1].add(
                row["doc_id"].split(":", 1)[0]
            )
        return qrels

    def save_benchmark(self, name: str, metadata: dict, metrics: dict) -> int:
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Benchmark name must not be empty.")
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO regression_benchmarks(name, metadata_json, metrics_json) "
                "VALUES (?, ?, ?)",
                (
                    normalized_name,
                    json.dumps(metadata, ensure_ascii=False),
                    json.dumps(metrics, ensure_ascii=False),
                ),
            )
            return int(cursor.lastrowid)

    def list_benchmarks(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, name, created_at, metadata_json "
                "FROM regression_benchmarks ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [
            {"id": row["id"], "name": row["name"], "created_at": row["created_at"],
             "metadata": json.loads(row["metadata_json"])}
            for row in rows
        ]

    def load_benchmark(self, benchmark_id: int) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, name, created_at, metadata_json, metrics_json "
                "FROM regression_benchmarks WHERE id = ?",
                (benchmark_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Benchmark {benchmark_id} does not exist.")
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "metadata": json.loads(row["metadata_json"]),
            "metrics": json.loads(row["metrics_json"]),
        }

    def create_backup(self) -> bytes:
        handle = tempfile.NamedTemporaryFile(
            prefix="rag-lab-backup-", suffix=".sqlite3",
            dir=self.path.parent, delete=False,
        )
        backup_path = Path(handle.name)
        handle.close()
        try:
            destination = sqlite3.connect(backup_path)
            try:
                with self._connection() as source:
                    source.backup(destination)
            finally:
                destination.close()
            if backup_path.stat().st_size > MAX_BACKUP_BYTES:
                raise ValueError("Database backup exceeds the 50 MB limit.")
            return backup_path.read_bytes()
        finally:
            backup_path.unlink(missing_ok=True)

    def restore_backup(self, payload: bytes) -> None:
        if not payload:
            raise ValueError("Backup file is empty.")
        if len(payload) > MAX_BACKUP_BYTES:
            raise ValueError("Backup file exceeds the 50 MB limit.")

        with tempfile.TemporaryDirectory(prefix="rag-lab-restore-", dir=self.path.parent) as temp:
            candidate = Path(temp) / "restore.sqlite3"
            candidate.write_bytes(payload)
            connection = sqlite3.connect(candidate)
            try:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                tables = {
                    row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                required_columns = {
                    "collections": {"name", "created_at"},
                    "documents": {
                        "collection_name", "doc_id", "title", "text", "metadata_json",
                    },
                    "custom_qrels": {"query", "intent", "relevant_json"},
                    "custom_relations": {"source", "target", "relation", "weight"},
                    "experiments": {
                        "id", "name", "created_at", "settings_json", "archive",
                    },
                    "result_feedback": {
                        "query", "doc_id", "relevant", "retriever", "updated_at",
                    },
                    "regression_benchmarks": {
                        "id", "name", "created_at", "metadata_json", "metrics_json",
                    },
                }
                actual_columns = {
                    table: {
                        row[1] for row in connection.execute(
                            f"PRAGMA table_info({table})"
                        ).fetchall()
                    }
                    for table in required_columns
                    if table in tables
                }
                foreign_key_error = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchone()
            except sqlite3.DatabaseError as error:
                raise ValueError(f"Backup is not a readable SQLite database: {error}") from error
            finally:
                connection.close()

            required_tables = {
                "collections", "documents", "custom_qrels", "custom_relations",
                "experiments", "result_feedback", "regression_benchmarks",
            }
            if integrity != "ok":
                raise ValueError(f"Backup integrity check failed: {integrity}")
            if version != 1 or not required_tables.issubset(tables):
                raise ValueError("Backup was created by an incompatible RAG Retrieval Lab version.")
            if any(
                not expected.issubset(actual_columns.get(table, set()))
                for table, expected in required_columns.items()
            ):
                raise ValueError("Backup is missing required RAG Retrieval Lab database columns.")
            if foreign_key_error:
                raise ValueError("Backup contains invalid collection/document relationships.")
            os.replace(candidate, self.path)
        self._initialize()
