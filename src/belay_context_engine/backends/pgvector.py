"""
PostgreSQL + pgvector VectorStore backend.

This is the Phase 3 reference backend, used when a Belay home-brain runs on
the same machine as a Postgres instance with the pgvector extension.  It is
suitable for deployments that require a persistent, production-grade vector
store without additional service dependencies beyond PostgreSQL.

Installation
------------
Install the optional extra:

    pip install 'belay-context-engine[pgvector]'

This adds ``psycopg[binary]`` and ``pgvector`` to the environment.

Requirements
------------
- PostgreSQL ≥ 14 with the ``vector`` extension installed.
- The ``pgvector`` Python package wraps the type and registers the codec.
- The caller must supply a DSN (Data Source Name) or a psycopg connection.

Usage
-----
>>> from belay_context_engine.backends.pgvector import PgvectorStore
>>> store = PgvectorStore(
...     dsn="postgresql://user:pass@localhost:5432/belay",
...     embedding_dim=384,
... )

Schema
------
One table with a pgvector column:

``memories``
    Same logical schema as the SQLite backend.  The ``embedding`` column is
    ``vector({dim})``.  The primary key is ``memory_id`` (UUID as TEXT).

An ``ivfflat`` index is created on the ``embedding`` column on first
``_init_schema()`` call.  For Phase 1 scales (<100K memories), flat scan is
fine; the index improves Phase 3 recall latency.

Connection management
---------------------
This implementation uses synchronous psycopg3 (``psycopg`` package, not
``psycopg2``).  One connection per instance.  For production use, wrap in a
connection pool (``psycopg_pool`` or SQLAlchemy).

Error contract
--------------
All ``psycopg`` exceptions are caught and re-raised as ``VectorStoreError``
subclasses.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..errors import (
    EmbeddingDimensionMismatchError,
    VectorStoreConnectionError,
    VectorStoreError,
    VectorStoreNotFoundError,
    VectorStoreSchemaError,
)
from ..vectorstore import Memory, VectorStore

__all__ = ["PgvectorStore"]

_SCHEMA_VERSION = 1


class PgvectorStore(VectorStore):
    """PostgreSQL + pgvector VectorStore.

    Parameters
    ----------
    dsn:
        PostgreSQL connection string.
        Example: ``"postgresql://user:pass@localhost:5432/belay"``
    embedding_dim:
        Dimensionality of the embedding vectors.
    schema:
        PostgreSQL schema name (default: ``"public"``).
    """

    def __init__(
        self,
        dsn: str,
        embedding_dim: int,
        schema: str = "public",
    ) -> None:
        try:
            import psycopg  # noqa: F401
            from pgvector.psycopg import register_vector  # noqa: F401
        except ImportError as exc:
            raise VectorStoreConnectionError(
                "pgvector dependencies are not installed. "
                "Install with: pip install 'belay-context-engine[pgvector]'"
            ) from exc

        self._dim = embedding_dim
        self._schema = schema
        self._dsn = dsn

        try:
            import psycopg
            from pgvector.psycopg import register_vector

            self._conn = psycopg.connect(dsn, autocommit=False)
            register_vector(self._conn)
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Cannot connect to PostgreSQL at {dsn!r}: {exc}"
            ) from exc

        self._init_schema()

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
            raise EmbeddingDimensionMismatchError(
                self._dim, query_embedding.shape[0]
            )

        superseded_clause = "" if include_superseded else "AND superseded_by IS NULL"

        sql = f"""
            SELECT *,
                   1 - (embedding <=> %s::vector) AS cosine_sim
            FROM {self._schema}.memories
            WHERE is_active = TRUE
              {superseded_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        vec = query_embedding.astype(np.float32).tolist()
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, (vec, vec, k))
                rows = cur.fetchall()
                col_names = [desc.name for desc in cur.description]
        except Exception as exc:
            raise VectorStoreError(f"search() failed: {exc}") from exc

        results: list[Memory] = []
        for row in rows:
            row_dict = dict(zip(col_names, row))
            results.append(self._row_to_memory(row_dict))
        return results

    def upsert(self, memory: Memory) -> None:
        if memory.embedding is not None and memory.embedding.shape[0] != self._dim:
            raise EmbeddingDimensionMismatchError(
                self._dim, memory.embedding.shape[0]
            )

        vec = (
            memory.embedding.astype(np.float32).tolist()
            if memory.embedding is not None
            else None
        )

        sql = f"""
            INSERT INTO {self._schema}.memories
                (memory_id, content, content_hash, layer, tags, importance,
                 embedding, created_at, updated_at, superseded_by,
                 is_active, source, metadata)
            VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::vector, %s, %s, %s,
                    %s, %s, %s::jsonb)
            ON CONFLICT (memory_id) DO UPDATE SET
                content       = EXCLUDED.content,
                content_hash  = EXCLUDED.content_hash,
                layer         = EXCLUDED.layer,
                tags          = EXCLUDED.tags,
                importance    = EXCLUDED.importance,
                embedding     = EXCLUDED.embedding,
                updated_at    = EXCLUDED.updated_at,
                superseded_by = EXCLUDED.superseded_by,
                is_active     = EXCLUDED.is_active,
                source        = EXCLUDED.source,
                metadata      = EXCLUDED.metadata
        """
        try:
            with self._conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        memory.memory_id,
                        memory.content,
                        memory.content_hash,
                        memory.layer,
                        json.dumps(memory.tags),
                        memory.importance,
                        vec,
                        memory.created_at.isoformat(),
                        memory.updated_at.isoformat(),
                        memory.superseded_by,
                        memory.is_active,
                        memory.source,
                        json.dumps(memory.metadata),
                    ),
                )
            self._conn.commit()
        except Exception as exc:
            self._conn.rollback()
            raise VectorStoreError(f"upsert() failed: {exc}") from exc

    def delete(self, memory_id: str) -> None:
        sql = f"""
            UPDATE {self._schema}.memories
            SET is_active = FALSE
            WHERE memory_id = %s
        """
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, (memory_id,))
                count = cur.rowcount
            self._conn.commit()
        except Exception as exc:
            self._conn.rollback()
            raise VectorStoreError(f"delete() failed: {exc}") from exc
        if count == 0:
            raise VectorStoreNotFoundError(memory_id)

    def get(self, memory_id: str) -> Memory:
        sql = f"""
            SELECT * FROM {self._schema}.memories
            WHERE memory_id = %s
        """
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, (memory_id,))
                row = cur.fetchone()
                col_names = [desc.name for desc in cur.description]
        except Exception as exc:
            raise VectorStoreError(f"get() failed: {exc}") from exc
        if row is None:
            raise VectorStoreNotFoundError(memory_id)
        return self._row_to_memory(dict(zip(col_names, row)))

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        ddl = f"""
            CREATE EXTENSION IF NOT EXISTS vector;

            CREATE TABLE IF NOT EXISTS {self._schema}.memories (
                memory_id       TEXT        PRIMARY KEY,
                content         TEXT        NOT NULL,
                content_hash    TEXT        NOT NULL,
                layer           TEXT        NOT NULL DEFAULT 'domain',
                tags            JSONB       NOT NULL DEFAULT '[]',
                importance      REAL        NOT NULL DEFAULT 0.5,
                embedding       vector({self._dim}),
                created_at      TIMESTAMPTZ NOT NULL,
                updated_at      TIMESTAMPTZ NOT NULL,
                superseded_by   TEXT,
                is_active       BOOLEAN     NOT NULL DEFAULT TRUE,
                source          TEXT,
                metadata        JSONB       NOT NULL DEFAULT '{{}}'
            );

            CREATE INDEX IF NOT EXISTS idx_memories_content_hash
                ON {self._schema}.memories(content_hash);
            CREATE INDEX IF NOT EXISTS idx_memories_is_active
                ON {self._schema}.memories(is_active);
        """
        ivfflat = f"""
            CREATE INDEX IF NOT EXISTS idx_memories_embedding_ivfflat
                ON {self._schema}.memories
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
        """
        try:
            with self._conn.cursor() as cur:
                cur.execute(ddl)
                try:
                    cur.execute(ivfflat)
                except Exception:
                    # ivfflat index may fail on empty table; non-fatal
                    pass
            self._conn.commit()
        except Exception as exc:
            self._conn.rollback()
            raise VectorStoreSchemaError(
                f"pgvector schema init failed: {exc}"
            ) from exc

    @staticmethod
    def _row_to_memory(row: dict[str, Any]) -> Memory:
        from datetime import datetime, timezone

        def _parse_dt(v: Any) -> datetime:
            if isinstance(v, datetime):
                if v.tzinfo is None:
                    return v.replace(tzinfo=timezone.utc)
                return v
            dt = datetime.fromisoformat(str(v))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt

        emb_raw = row.get("embedding")
        embedding: np.ndarray | None = None
        if emb_raw is not None:
            if isinstance(emb_raw, (list, tuple)):
                embedding = np.array(emb_raw, dtype=np.float32)
            elif isinstance(emb_raw, np.ndarray):
                embedding = emb_raw.astype(np.float32)

        tags = row.get("tags", [])
        if isinstance(tags, str):
            tags = json.loads(tags)

        metadata = row.get("metadata", {})
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return Memory(
            memory_id=row["memory_id"],
            content=row["content"],
            content_hash=row["content_hash"],
            layer=row["layer"],
            tags=tags,
            importance=float(row["importance"]),
            embedding=embedding,
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
            superseded_by=row.get("superseded_by"),
            is_active=bool(row.get("is_active", True)),
            source=row.get("source"),
            metadata=metadata,
        )
