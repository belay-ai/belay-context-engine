"""
Integration tests for the pgvector VectorStore backend.

These tests are SKIPPED unless a Postgres DSN is available via the environment
variable ``BELAY_TEST_PG_DSN``.

Example:
    BELAY_TEST_PG_DSN=postgresql://postgres:postgres@localhost:5432/belay_test \\
    pytest tests/test_vectorstore_pgvector.py

If testcontainers is installed (``pip install testcontainers[postgresql]``),
the fixture will spin up a Postgres container automatically.
"""

from __future__ import annotations

import os
from typing import Generator

import numpy as np
import pytest

# Skip entire module if psycopg not installed
pytest.importorskip("psycopg", reason="psycopg not installed")
pytest.importorskip("pgvector", reason="pgvector not installed")

from belay_context_engine.backends.pgvector import PgvectorStore
from belay_context_engine.errors import (
    EmbeddingDimensionMismatchError,
    VectorStoreNotFoundError,
)
from belay_context_engine.vectorstore import Memory
from datetime import datetime, timezone

DIM = 8
_TEST_DSN_ENV = "BELAY_TEST_PG_DSN"


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _unit_vec(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _mem(memory_id: str, embedding: np.ndarray | None = None) -> Memory:
    return Memory(
        memory_id=memory_id,
        content=f"content of {memory_id}",
        content_hash=f"hash_{memory_id}",
        layer="domain",
        embedding=embedding or _unit_vec(seed=hash(memory_id) % 100),
        created_at=_utcnow(),
        updated_at=_utcnow(),
    )


def _get_dsn() -> str | None:
    return os.environ.get(_TEST_DSN_ENV)


def _try_testcontainers_dsn() -> str | None:
    """Try to start a testcontainers Postgres and return its DSN."""
    try:
        from testcontainers.postgres import PostgresContainer  # type: ignore[import]

        container = PostgresContainer("postgres:15")
        container.start()
        dsn = container.get_connection_url()
        # testcontainers returns a SQLAlchemy DSN; convert to psycopg format
        dsn = dsn.replace("postgresql+psycopg2://", "postgresql://")
        return dsn
    except Exception:
        return None


@pytest.fixture(scope="module")
def pg_dsn() -> Generator[str, None, None]:
    """Provide a Postgres DSN for testing.

    Priority:
    1. BELAY_TEST_PG_DSN environment variable
    2. testcontainers (if installed)
    3. Skip
    """
    dsn = _get_dsn()
    if dsn:
        yield dsn
        return

    dsn = _try_testcontainers_dsn()
    if dsn:
        yield dsn
        return

    pytest.skip(
        f"No Postgres available. Set {_TEST_DSN_ENV} or install testcontainers."
    )


@pytest.fixture
def store(pg_dsn: str) -> Generator[PgvectorStore, None, None]:
    s = PgvectorStore(dsn=pg_dsn, embedding_dim=DIM)
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------


class TestPgUpsertGet:
    def test_upsert_and_get(self, store: PgvectorStore) -> None:
        m = _mem("pg_m1")
        store.upsert(m)
        fetched = store.get("pg_m1")
        assert fetched.memory_id == "pg_m1"
        assert fetched.content == m.content

    def test_get_returns_embedding(self, store: PgvectorStore) -> None:
        v = _unit_vec(seed=5)
        m = _mem("pg_m2", embedding=v)
        store.upsert(m)
        fetched = store.get("pg_m2")
        assert fetched.embedding is not None
        np.testing.assert_allclose(fetched.embedding, v, atol=1e-4)

    def test_get_missing_raises(self, store: PgvectorStore) -> None:
        with pytest.raises(VectorStoreNotFoundError):
            store.get("pg_nonexistent")

    def test_delete_marks_inactive(self, store: PgvectorStore) -> None:
        m = _mem("pg_m3")
        store.upsert(m)
        store.delete("pg_m3")
        fetched = store.get("pg_m3")
        assert fetched.is_active is False

    def test_delete_missing_raises(self, store: PgvectorStore) -> None:
        with pytest.raises(VectorStoreNotFoundError):
            store.delete("pg_ghost")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class TestPgSearch:
    def test_search_returns_nearest(self, store: PgvectorStore) -> None:
        base = _unit_vec(seed=10)
        similar = base + 0.01 * _unit_vec(seed=11)
        similar = similar / np.linalg.norm(similar)

        store.upsert(_mem("pg_s1", embedding=similar))
        store.upsert(_mem("pg_s2", embedding=-base))  # opposite

        results = store.search(base, k=1)
        assert len(results) >= 1
        # Nearest should be pg_s1
        assert results[0].memory_id == "pg_s1"

    def test_search_wrong_dimension_raises(self, store: PgvectorStore) -> None:
        with pytest.raises(EmbeddingDimensionMismatchError):
            store.search(np.ones(DIM + 1, dtype=np.float32), k=5)
