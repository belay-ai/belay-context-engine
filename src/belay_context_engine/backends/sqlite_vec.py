"""
SQLite + sqlite-vec VectorStore backend.

This is the Phase 1 reference backend.  It requires only a single file (or an
in-memory database) and has no external service dependencies — aligned with
Belay's "single binary, no Docker" Phase 1 architecture.

Installation
------------
Install the optional extra:

    pip install 'belay-context-engine[sqlite-vec]'

This adds ``sqlite-vec`` to the environment.

Usage
-----
>>> from belay_context_engine.backends.sqlite_vec import SQLiteVecStore
>>> store = SQLiteVecStore.create_in_memory(embedding_dim=384)
>>> # or: store = SQLiteVecStore("/path/to/memories.db", embedding_dim=384)

Schema
------
Two tables:

``memories``
    Projection table.  Canonical record for each memory.  Updated on every
    upsert.  Soft-deletes set ``is_active = 0``.

``memories_vec``
    Virtual table managed by sqlite-vec.  Stores the dense embedding alongside
    the ``memory_id`` rowid.  KNN queries run against this table.

The two tables are joined on ``memories.rowid = memories_vec.rowid`` (sqlite-vec
uses rowid as the primary vector key).

Thread safety
-------------
Each ``SQLiteVecStore`` instance holds a single ``sqlite3.Connection``.  It is
NOT thread-safe.  Use one instance per thread/coroutine.  For concurrent usage,
open multiple instances against the same database file (SQLite WAL mode is
enabled by default).

Error contract
--------------
All ``sqlite3`` exceptions are caught and re-raised as ``VectorStoreError``
subclasses as specified in the ``VectorStore`` contract.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import (
    EmbeddingDimensionMismatchError,
    VectorStoreConnectionError,
    VectorStoreNotFoundError,
    VectorStoreSchemaError,
    VectorStoreError,
)
from ..vectorstore import Memory, VectorStore

__all__ = ["SQLiteVecStore"]

_SCHEMA_VERSION = 1

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS _meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id       TEXT    NOT NULL UNIQUE,
    content         TEXT    NOT NULL,
    content_hash    TEXT    NOT NULL,
    layer           TEXT    NOT NULL DEFAULT 'domain',
    tags            TEXT    NOT NULL DEFAULT '[]',   -- JSON array
    importance      REAL    NOT NULL DEFAULT 0.5,
    created_at      TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL,
    superseded_by   TEXT,
    is_active       INTEGER NOT NULL DEFAULT 1,
    source          TEXT,
    metadata        TEXT    NOT NULL DEFAULT '{}'    -- JSON object
);

CREATE INDEX IF NOT EXISTS idx_memories_memory_id  ON memories(memory_id);
CREATE INDEX IF NOT EXISTS idx_memories_content_hash ON memories(content_hash);
CREATE INDEX IF NOT EXISTS idx_memories_is_active  ON memories(is_active);
"""


class SQLiteVecStore(VectorStore):
    """SQLite + sqlite-vec VectorStore.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file, or ``":memory:"`` for an in-memory
        database.
    embedding_dim:
        Dimensionality of the embedding vectors.  Must be consistent across
        all memories in this store.  Set on first construction; subsequent
        instances against the same file must use the same dimension.
    """

    def __init__(self, db_path: str | Path, embedding_dim: int) -> None:
        try:
            import sqlite_vec  # noqa: F401
        except ImportError as exc:
            raise VectorStoreConnectionError(
                "sqlite-vec is not installed. "
                "Install with: pip install 'belay-context-engine[sqlite-vec]'"
            ) from exc

        self._dim = embedding_dim
        db_str = str(db_path)

        try:
            self._conn = sqlite3.connect(db_str, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            # enable_load_extension must be called before loading sqlite-vec.
            # It is disabled again immediately after loading.
            self._conn.enable_load_extension(True)
            import sqlite_vec as sv
            sv.load(self._conn)
            self._conn.enable_load_extension(False)
        except sqlite3.Error as exc:
            raise VectorStoreConnectionError(
                f"Cannot open SQLite database {db_str!r}: {exc}"
            ) from exc

        self._init_schema()

    @classmethod
    def create_in_memory(cls, embedding_dim: int) -> "SQLiteVecStore":
        """Create a transient in-memory store (useful for tests)."""
        return cls(":memory:", embedding_dim=embedding_dim)

    # ------------------------------------------------------------------
    # VectorStore interface
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[Memory]:
        filter = filter or {}
        include_superseded: bool = bool(filter.get("include_superseded", False))

        if query_embedding.shape[0] != self._dim:
            raise EmbeddingDimensionMismatchError(self._dim, query_embedding.shape[0])

        import sqlite_vec as sv
        vec_bytes = sv.serialize_float32(
            query_embedding.astype(np.float32).tolist()
        )

        # KNN search using sqlite-vec MATCH syntax (v0.1.x API).
        # Fetches k*3 candidates for post-filter headroom.
        try:
            cur = self._conn.execute(
                """
                SELECT
                    mv.rowid,
                    mv.distance
                FROM memories_vec mv
                WHERE mv.embedding MATCH ?
                ORDER BY mv.distance
                LIMIT ?
                """,
                (vec_bytes, k * 3),
            )
            rows = cur.fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"search() KNN query failed: {exc}") from exc

        if not rows:
            return []

        rowids = [r["rowid"] for r in rows]
        distance_map: dict[int, float] = {r["rowid"]: r["distance"] for r in rows}

        placeholders = ",".join("?" * len(rowids))
        extra_filter = "" if include_superseded else "AND m.superseded_by IS NULL"

        try:
            cur = self._conn.execute(
                f"""
                SELECT m.*
                FROM memories m
                WHERE m.id IN ({placeholders})
                  AND m.is_active = 1
                  {extra_filter}
                """,
                rowids,
            )
            mem_rows = cur.fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"search() memory fetch failed: {exc}") from exc

        results: list[tuple[Memory, float]] = []
        for row in mem_rows:
            try:
                emb = self._load_embedding(row["id"])
            except VectorStoreError:
                emb = None
            mem = self._row_to_memory(row, emb)
            dist = distance_map.get(row["id"], 1.0)
            # sqlite-vec returns L2 distance; approximate cosine via normalised vecs
            # but store pre-normalised embeddings and use raw distance for ranking.
            # Actual cosine similarity is computed in algorithm.py.
            results.append((mem, dist))

        # Sort by ascending distance (nearest first)
        results.sort(key=lambda t: t[1])
        return [m for m, _ in results[:k]]

    def upsert(self, memory: Memory) -> None:
        if memory.embedding is not None and memory.embedding.shape[0] != self._dim:
            raise EmbeddingDimensionMismatchError(
                self._dim, memory.embedding.shape[0]
            )

        tags_json = json.dumps(memory.tags)
        meta_json = json.dumps(memory.metadata)
        created_str = memory.created_at.isoformat()
        updated_str = memory.updated_at.isoformat()

        try:
            with self._conn:
                # Upsert the projection row
                self._conn.execute(
                    """
                    INSERT INTO memories
                        (memory_id, content, content_hash, layer, tags,
                         importance, created_at, updated_at, superseded_by,
                         is_active, source, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_id) DO UPDATE SET
                        content       = excluded.content,
                        content_hash  = excluded.content_hash,
                        layer         = excluded.layer,
                        tags          = excluded.tags,
                        importance    = excluded.importance,
                        updated_at    = excluded.updated_at,
                        superseded_by = excluded.superseded_by,
                        is_active     = excluded.is_active,
                        source        = excluded.source,
                        metadata      = excluded.metadata
                    """,
                    (
                        memory.memory_id,
                        memory.content,
                        memory.content_hash,
                        memory.layer,
                        tags_json,
                        memory.importance,
                        created_str,
                        updated_str,
                        memory.superseded_by,
                        int(memory.is_active),
                        memory.source,
                        meta_json,
                    ),
                )

                # Get the rowid for the vec table
                row = self._conn.execute(
                    "SELECT id FROM memories WHERE memory_id = ?",
                    (memory.memory_id,),
                ).fetchone()
                rowid = row["id"]

                if memory.embedding is not None:
                    import sqlite_vec as sv
                    vec_bytes = sv.serialize_float32(
                        memory.embedding.astype(np.float32).tolist()
                    )
                    # sqlite-vec virtual tables do not support UPSERT.
                    # Use DELETE + INSERT to handle both insert and update cases.
                    self._conn.execute(
                        "DELETE FROM memories_vec WHERE rowid = ?",
                        (rowid,),
                    )
                    self._conn.execute(
                        "INSERT INTO memories_vec (rowid, embedding) VALUES (?, ?)",
                        (rowid, vec_bytes),
                    )
        except sqlite3.Error as exc:
            raise VectorStoreError(f"upsert() failed: {exc}") from exc

    def delete(self, memory_id: str) -> None:
        try:
            with self._conn:
                result = self._conn.execute(
                    "UPDATE memories SET is_active = 0 WHERE memory_id = ?",
                    (memory_id,),
                )
        except sqlite3.Error as exc:
            raise VectorStoreError(f"delete() failed: {exc}") from exc
        if result.rowcount == 0:
            raise VectorStoreNotFoundError(memory_id)

    def get(self, memory_id: str) -> Memory:
        try:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise VectorStoreError(f"get() failed: {exc}") from exc
        if row is None:
            raise VectorStoreNotFoundError(memory_id)
        try:
            emb = self._load_embedding(row["id"])
        except VectorStoreError:
            emb = None
        return self._row_to_memory(row, emb)

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        try:
            self._conn.executescript(_DDL)
            # Create the vec virtual table with the correct dimension
            self._conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
                USING vec0(
                    rowid INTEGER PRIMARY KEY,
                    embedding FLOAT[{self._dim}]
                )
                """
            )
            self._conn.commit()

            # Check or set stored dimension
            row = self._conn.execute(
                "SELECT value FROM _meta WHERE key = 'embedding_dim'"
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO _meta (key, value) VALUES ('embedding_dim', ?)",
                    (str(self._dim),),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO _meta (key, value) "
                    "VALUES ('schema_version', ?)",
                    (str(_SCHEMA_VERSION),),
                )
                self._conn.commit()
            else:
                stored_dim = int(row["value"])
                if stored_dim != self._dim:
                    raise VectorStoreSchemaError(
                        f"Database was created with embedding_dim={stored_dim} "
                        f"but this instance uses embedding_dim={self._dim}"
                    )
        except sqlite3.Error as exc:
            raise VectorStoreSchemaError(
                f"Schema initialisation failed: {exc}"
            ) from exc

    def _load_embedding(self, rowid: int) -> np.ndarray | None:
        """Load the embedding bytes for a given memories.id rowid."""
        try:
            row = self._conn.execute(
                "SELECT embedding FROM memories_vec WHERE rowid = ?",
                (rowid,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise VectorStoreError(
                f"embedding load failed for rowid {rowid}: {exc}"
            ) from exc
        if row is None:
            return None
        raw = row[0]
        if raw is None:
            return None
        return np.frombuffer(raw, dtype=np.float32).copy()

    @staticmethod
    def _row_to_memory(row: sqlite3.Row, embedding: np.ndarray | None) -> Memory:
        from datetime import datetime, timezone

        def _parse_dt(s: str) -> datetime:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt

        return Memory(
            memory_id=row["memory_id"],
            content=row["content"],
            content_hash=row["content_hash"],
            layer=row["layer"],
            tags=json.loads(row["tags"]),
            importance=row["importance"],
            embedding=embedding,
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
            superseded_by=row["superseded_by"],
            is_active=bool(row["is_active"]),
            source=row["source"],
            metadata=json.loads(row["metadata"]),
        )
