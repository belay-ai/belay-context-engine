"""
Integration tests for the SQLite + sqlite-vec VectorStore backend.

Tests use an in-memory SQLite database (no file I/O).

All tests are skipped if sqlite-vec is not installed.

Coverage:
- create_in_memory()
- upsert() + get() round-trip
- upsert() idempotency (same content_hash, same memory_id)
- delete() soft-delete
- search() returns nearest neighbors
- search() excludes superseded memories by default
- search() includes superseded when filter asks for it
- search() respects k limit
- EmbeddingDimensionMismatchError on wrong-dim search
- VectorStoreNotFoundError on missing memory_id
- close()
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

import numpy as np
import pytest

# Skip all tests if sqlite-vec not installed
pytest.importorskip("sqlite_vec", reason="sqlite-vec not installed")

from belay_context_engine.backends.sqlite_vec import SQLiteVecStore
from belay_context_engine.errors import (
    EmbeddingDimensionMismatchError,
    VectorStoreNotFoundError,
    VectorStoreSchemaError,
)
from belay_context_engine.vectorstore import Memory

DIM = 8


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _unit_vec(dim: int = DIM, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _mem(
    memory_id: str,
    embedding: np.ndarray | None = None,
    superseded_by: str | None = None,
    is_active: bool = True,
) -> Memory:
    return Memory(
        memory_id=memory_id,
        content=f"content of {memory_id}",
        content_hash=f"hash_{memory_id}",
        layer="domain",
        embedding=embedding if embedding is not None else _unit_vec(seed=hash(memory_id) % 100),
        created_at=_utcnow(),
        updated_at=_utcnow(),
        superseded_by=superseded_by,
        is_active=is_active,
    )


@pytest.fixture
def store() -> Generator[SQLiteVecStore, None, None]:
    s = SQLiteVecStore.create_in_memory(embedding_dim=DIM)
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------


class TestUpsertGet:
    def test_upsert_and_get_round_trip(self, store: SQLiteVecStore) -> None:
        m = _mem("m1")
        store.upsert(m)
        fetched = store.get("m1")
        assert fetched.memory_id == "m1"
        assert fetched.content == m.content
        assert fetched.layer == "domain"

    def test_get_returns_embedding(self, store: SQLiteVecStore) -> None:
        v = _unit_vec(seed=5)
        m = _mem("m1", embedding=v)
        store.upsert(m)
        fetched = store.get("m1")
        assert fetched.embedding is not None
        assert fetched.embedding.shape == (DIM,)
        np.testing.assert_allclose(fetched.embedding, v, atol=1e-5)

    def test_upsert_idempotent_same_content_hash(self, store: SQLiteVecStore) -> None:
        m = _mem("m1")
        store.upsert(m)
        store.upsert(m)  # second call with identical content_hash should not raise
        fetched = store.get("m1")
        assert fetched.memory_id == "m1"

    def test_upsert_updates_superseded_by(self, store: SQLiteVecStore) -> None:
        m = _mem("m1")
        store.upsert(m)
        # Simulate supersession
        m_updated = Memory(
            **{**m.__dict__, "superseded_by": "m2", "content_hash": "newhash"}
        )
        store.upsert(m_updated)
        fetched = store.get("m1")
        assert fetched.superseded_by == "m2"

    def test_get_missing_raises(self, store: SQLiteVecStore) -> None:
        with pytest.raises(VectorStoreNotFoundError):
            store.get("nonexistent")


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_marks_inactive(self, store: SQLiteVecStore) -> None:
        m = _mem("m1")
        store.upsert(m)
        store.delete("m1")
        fetched = store.get("m1")  # get() returns regardless of active status
        assert fetched.is_active is False

    def test_delete_nonexistent_raises(self, store: SQLiteVecStore) -> None:
        with pytest.raises(VectorStoreNotFoundError):
            store.delete("ghost")

    def test_deleted_excluded_from_search(self, store: SQLiteVecStore) -> None:
        v = _unit_vec(seed=0)
        m = _mem("m1", embedding=v)
        store.upsert(m)
        store.delete("m1")
        results = store.search(v, k=10)
        assert all(r.memory_id != "m1" for r in results)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class TestSearch:
    def test_search_returns_nearest(self, store: SQLiteVecStore) -> None:
        # Insert two very similar and one very different
        base = _unit_vec(seed=0)
        similar = (base + 0.01 * _unit_vec(seed=1))
        similar = similar / np.linalg.norm(similar)
        distant = -base  # opposite direction

        store.upsert(_mem("similar", embedding=similar))
        store.upsert(_mem("distant", embedding=distant))

        results = store.search(base, k=1)
        assert len(results) == 1
        assert results[0].memory_id == "similar"

    def test_search_returns_at_most_k(self, store: SQLiteVecStore) -> None:
        for i in range(5):
            store.upsert(_mem(f"m{i}", embedding=_unit_vec(seed=i)))
        results = store.search(_unit_vec(seed=99), k=2)
        assert len(results) <= 2

    def test_search_empty_store(self, store: SQLiteVecStore) -> None:
        results = store.search(_unit_vec(), k=5)
        assert results == []

    def test_search_excludes_superseded_by_default(self, store: SQLiteVecStore) -> None:
        v = _unit_vec(seed=0)
        old = Memory(
            **{
                **_mem("old", embedding=v).__dict__,
                "superseded_by": "new",
            }
        )
        new = _mem("new", embedding=v)
        store.upsert(old)
        store.upsert(new)

        results = store.search(v, k=10)
        ids = [r.memory_id for r in results]
        assert "old" not in ids
        assert "new" in ids

    def test_search_includes_superseded_when_requested(
        self, store: SQLiteVecStore
    ) -> None:
        v = _unit_vec(seed=0)
        old = Memory(
            **{
                **_mem("old", embedding=v).__dict__,
                "superseded_by": "new",
            }
        )
        new = _mem("new", embedding=v)
        store.upsert(old)
        store.upsert(new)

        results = store.search(v, k=10, filter={"include_superseded": True})
        ids = [r.memory_id for r in results]
        assert "old" in ids
        assert "new" in ids

    def test_search_wrong_dimension_raises(self, store: SQLiteVecStore) -> None:
        store.upsert(_mem("m1"))
        with pytest.raises(EmbeddingDimensionMismatchError):
            store.search(np.ones(DIM + 1, dtype=np.float32), k=5)


# ---------------------------------------------------------------------------
# Schema / dimension mismatch
# ---------------------------------------------------------------------------


class TestDimensionMismatch:
    def test_upsert_wrong_dimension_raises(self) -> None:
        store = SQLiteVecStore.create_in_memory(embedding_dim=8)
        wrong_dim_mem = _mem("m1", embedding=np.ones(16, dtype=np.float32))
        try:
            with pytest.raises(EmbeddingDimensionMismatchError):
                store.upsert(wrong_dim_mem)
        finally:
            store.close()

    def test_reopening_with_wrong_dim_raises(self, tmp_path: pytest.TempPath) -> None:
        db_path = tmp_path / "test.db"
        s1 = SQLiteVecStore(str(db_path), embedding_dim=8)
        s1.upsert(_mem("m1"))
        s1.close()

        with pytest.raises(VectorStoreSchemaError):
            SQLiteVecStore(str(db_path), embedding_dim=16)
