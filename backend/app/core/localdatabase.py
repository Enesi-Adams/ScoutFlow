from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "scoutflow_local.db"

_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: dict[Path, threading.Lock] = {}


def _get_db_lock(db_path: Path) -> threading.Lock:
    resolved = db_path.resolve()
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _DB_LOCKS[resolved] = lock
        return lock


class LocalDatabaseError(Exception):
    """Raised when a local SQLite document operation fails."""


class SQLiteLocal:
    """Simple MongoDB-style document store backed by SQLite."""

    def __init__(
        self,
        collection: str,
        data: dict[str, Any] | list[dict[str, Any]] | None = None,
        *,
        db_path: Path | str | None = None,
        auto_save: bool = False,
    ) -> None:
        self.collection = self._validate_collection(collection)
        self.data = data
        self.db_path = Path(db_path).resolve() if db_path is not None else DEFAULT_DB_PATH.resolve()
        self._lock = _get_db_lock(self.db_path)

        self._init_db()

        if auto_save and data is not None:
            self.save(data=data, collection=self.collection)

    @staticmethod
    def _validate_collection(collection: str | None) -> str:
        if not isinstance(collection, str) or not collection.strip():
            raise LocalDatabaseError("Collection name is required and must be a non-empty string.")
        return collection.strip()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        last_exc: sqlite3.Error | None = None

        for attempt in range(5):
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(
                    str(self.db_path),
                    timeout=30.0,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=30000;")
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                return conn
            except sqlite3.OperationalError as exc:
                last_exc = exc
                if conn is not None:
                    conn.close()
                if "locked" in str(exc).lower() and attempt < 4:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                break
            except sqlite3.Error as exc:
                if conn is not None:
                    conn.close()
                raise LocalDatabaseError(
                    f"Failed to connect to SQLite at {self.db_path}: {exc}"
                ) from exc

        raise LocalDatabaseError(
            f"Failed to connect to SQLite at {self.db_path}: {last_exc}"
        ) from last_exc

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS documents (
                            id TEXT PRIMARY KEY,
                            collection TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_documents_collection
                        ON documents (collection);
                        """
                    )
            except sqlite3.Error as exc:
                raise LocalDatabaseError(f"Failed to initialize SQLite schema: {exc}") from exc
            finally:
                conn.close()

    @staticmethod
    def _normalize_docs(
        data: dict[str, Any] | list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if data is None:
            raise LocalDatabaseError("Data is required when saving to a collection.")

        if isinstance(data, dict):
            docs = [data]
        elif isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
            docs = data
        else:
            raise LocalDatabaseError("Data must be a non-empty dict or list of dicts.")

        normalized: list[dict[str, Any]] = []
        for doc in docs:
            copy_doc = dict(doc)
            doc_id = copy_doc.get("_id") or copy_doc.get("id")
            if not doc_id or not isinstance(doc_id, str):
                doc_id = str(uuid.uuid4())
            copy_doc["_id"] = doc_id
            normalized.append(copy_doc)
        return normalized

    def save_data(
        self,
        data: dict[str, Any] | list[dict[str, Any]] | None = None,
        collection: str | None = None,
    ) -> list[str]:
        """Save one document (dict) or many documents (list[dict]) into a collection."""
        target_collection = (
            self._validate_collection(collection) if collection is not None else self.collection
        )
        payload_source = data if data is not None else self.data
        docs = self._normalize_docs(payload_source)

        now = datetime.now(UTC).isoformat()
        saved_ids: list[str] = []

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    for doc in docs:
                        doc_id = doc["_id"]
                        try:
                            serialized = json.dumps(doc, ensure_ascii=False)
                        except (TypeError, ValueError) as exc:
                            raise LocalDatabaseError(
                                f"Document is not JSON-serializable: {exc}"
                            ) from exc

                        conn.execute(
                            """
                            INSERT INTO documents (
                                id, collection, payload_json, created_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(id) DO UPDATE SET
                                collection = excluded.collection,
                                payload_json = excluded.payload_json,
                                updated_at = excluded.updated_at;
                            """,
                            (doc_id, target_collection, serialized, now, now),
                        )
                        saved_ids.append(doc_id)
            except LocalDatabaseError:
                conn.rollback()
                raise
            except sqlite3.Error as exc:
                conn.rollback()
                raise LocalDatabaseError(
                    f"Failed to save data to '{target_collection}': {exc}"
                ) from exc
            finally:
                conn.close()

        self.data = docs if len(docs) > 1 else docs[0]
        return saved_ids

    def pull_data(
        self,
        collection: str | None = None,
        *,
        filter_match: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Pull documents from a collection (no data argument required)."""
        target_collection = (
            self._validate_collection(collection) if collection is not None else self.collection
        )

        if limit is not None and (not isinstance(limit, int) or limit < 0):
            raise LocalDatabaseError("Limit must be a non-negative integer or None.")

        query = "SELECT payload_json FROM documents WHERE collection = ? ORDER BY created_at ASC"
        params: list[Any] = [target_collection]
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(query, params).fetchall()
            except sqlite3.Error as exc:
                raise LocalDatabaseError(
                    f"Failed to pull data from '{target_collection}': {exc}"
                ) from exc
            finally:
                conn.close()

        results: list[dict[str, Any]] = []
        for row in rows:
            try:
                doc = json.loads(row["payload_json"])
            except json.JSONDecodeError as exc:
                raise LocalDatabaseError(
                    f"Corrupted JSON record in collection '{target_collection}': {exc}"
                ) from exc

            if filter_match and not all(doc.get(k) == v for k, v in filter_match.items()):
                continue
            results.append(doc)

        return results

    # Optional aliases so callers can use save()/pull() as well
    save = save_data
    pull = pull_data