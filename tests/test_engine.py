"""
Integration tests for ContextEngine.

Tests use an in-memory SQLite + sqlite-vec backend.  All sqlite-vec tests
are skipped if the package is not installed.

Coverage:
- ingest() happy path: no conflict (no_match) -> MemoryCreatedPayload
- ingest() supersession path: new wins -> MemoryCreatedPayload + MemorySupersededPayload
- ingest() reject path: existing wins -> no events returned
- ingest() conflict path: multiple candidates above threshold -> conflict events
- detect_conflict(): read-ahead check, no store writes
- resolve_supersession(): explicit supersession
- read_head(): chain traversal
- AlreadySupersededError when superseding a superseded memory
- SupersessionCycleError when cycle would be created
- close() does not raise
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Generator

import numpy as np
import pytest

pytest.importorskip("sqlite_vec", reason="sqlite-vec not installed")

from belay_context_engine import (
    ContextEngine,
    ConflictDetectedPayload,
    MemoryCreatedPayload,
    MemorySupersededPayload,
)
from belay_context_engine.backends.sqlite_vec import SQLiteVecStore
from belay_context_engine.errors import (
    AlreadySupersededError,
    SupersessionCycleError,
    VectorStoreNotFoundError,
)
from belay_context_engine.vectorstore import Memory

DIM = 8
THRESHOLD = 0.65


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _unit_vec(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _mem(
    memory_id: str,
    embedding: np.ndarray | None = None,
    created_at: datetime | None = None,
    importance: float = 0.5,
) -> Memory:
    return Memory(
        memory_id=memory_id,
        content=f"Memory content: {memory_id}",
        content_hash=f"hash_{memory_id}",
        layer="domain",
        embedding=embedding if embedding is not None else _unit_vec(seed=hash(memory_id) % 100),
        created_at=created_at if created_at is not None else _utcnow(),
        importance=importance,
    )


@pytest.fixture
def engine() -> Generator[ContextEngine, None, None]:
    store = SQLiteVecStore.create_in_memory(embedding_dim=DIM)
    e = ContextEngine(store=store, threshold=THRESHOLD)
    yield e
    e.close()


# ---------------------------------------------------------------------------
# ingest — no_match (fresh memory)
# ---------------------------------------------------------------------------


class TestIngestNoMatch:
    def test_fresh_memory_returns_created_event(self, engine: ContextEngine) -> None:
        m = _mem("m1")
        events = engine.ingest(m)
        assert len(events) == 1
        assert isinstance(events[0], MemoryCreatedPayload)
        assert events[0].memory_id == "m1"

    def test_fresh_memory_stored(self, engine: ContextEngine) -> None:
        m = _mem("m1")
        engine.ingest(m)
        fetched = engine.store.get("m1")
        assert fetched.memory_id == "m1"

    def test_two_orthogonal_memories_no_supersession(
        self, engine: ContextEngine
    ) -> None:
        # Orthogonal embeddings: similarity ~0, no supersession
        v0 = np.zeros(DIM, dtype=np.float32)
        v0[0] = 1.0
        v1 = np.zeros(DIM, dtype=np.float32)
        v1[1] = 1.0

        m1 = _mem("m1", embedding=v0)
        m2 = _mem("m2", embedding=v1)

        e1 = engine.ingest(m1)
        e2 = engine.ingest(m2)

        assert len(e1) == 1
        assert isinstance(e1[0], MemoryCreatedPayload)
        assert len(e2) == 1
        assert isinstance(e2[0], MemoryCreatedPayload)


# ---------------------------------------------------------------------------
# ingest — supersession
# ---------------------------------------------------------------------------


class TestIngestSupersession:
    def test_new_memory_supersedes_old(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=1)
        old = _mem("old", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        new = _mem("new", embedding=v, created_at=_utcnow())

        engine.ingest(old)
        events = engine.ingest(new)

        event_types = {type(e).__name__ for e in events}
        assert "MemoryCreatedPayload" in event_types
        assert "MemorySupersededPayload" in event_types

    def test_superseded_memory_marked_in_store(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=2)
        old = _mem("old", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        new = _mem("new", embedding=v, created_at=_utcnow())

        engine.ingest(old)
        engine.ingest(new)

        old_fetched = engine.store.get("old")
        assert old_fetched.superseded_by == "new"

    def test_superseded_event_has_correct_ids(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=3)
        old = _mem("old", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        new = _mem("new", embedding=v, created_at=_utcnow())

        engine.ingest(old)
        events = engine.ingest(new)

        sup_events = [e for e in events if isinstance(e, MemorySupersededPayload)]
        assert len(sup_events) == 1
        assert sup_events[0].old_memory_id == "old"
        assert sup_events[0].new_memory_id == "new"


# ---------------------------------------------------------------------------
# ingest — reject (existing newer)
# ---------------------------------------------------------------------------


class TestIngestReject:
    def test_older_new_memory_rejected(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=4)
        existing = _mem("existing", embedding=v, created_at=_utcnow())
        older_new = _mem("older_new", embedding=v,
                         created_at=_utcnow() - timedelta(hours=1))

        engine.ingest(existing)
        events = engine.ingest(older_new)

        # Rejected: no events
        assert events == []

    def test_rejected_memory_not_stored(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=5)
        existing = _mem("existing", embedding=v, created_at=_utcnow())
        older_new = _mem("older_new", embedding=v,
                         created_at=_utcnow() - timedelta(hours=1))

        engine.ingest(existing)
        engine.ingest(older_new)

        with pytest.raises(VectorStoreNotFoundError):
            engine.store.get("older_new")


# ---------------------------------------------------------------------------
# ingest — conflict
# ---------------------------------------------------------------------------


class TestIngestConflict:
    def _setup_two_active_similar(
        self, engine: ContextEngine, id_a: str, id_b: str
    ) -> tuple[Memory, Memory]:
        """Insert two memories with similar but not identical embeddings
        at the same timestamp.  The second insert should supersede the first
        (both same-ts + same-importance).  To get a true 2-head conflict,
        we need to bypass the engine and insert directly into the store."""
        ts = _utcnow()
        v = _unit_vec(seed=6)
        # Slightly different embeddings to be distinct chain heads
        v2 = _unit_vec(seed=7)
        # Make v2 very similar to v (high cosine similarity)
        v2_similar = (0.9 * v + 0.1 * v2)
        v2_similar = v2_similar / np.linalg.norm(v2_similar)

        m_a = Memory(
            memory_id=id_a, content=f"content {id_a}", content_hash=f"hash_{id_a}",
            layer="domain", embedding=v, created_at=ts, importance=0.5,
        )
        m_b = Memory(
            memory_id=id_b, content=f"content {id_b}", content_hash=f"hash_{id_b}",
            layer="domain", embedding=v2_similar, created_at=ts, importance=0.5,
        )
        # Insert directly into store (bypasses engine supersession logic)
        engine.store.upsert(m_a)
        engine.store.upsert(m_b)
        return m_a, m_b

    def test_conflict_emits_conflict_event(self, engine: ContextEngine) -> None:
        # Insert two active memories with similar embeddings at the same timestamp.
        # Then ingest a third memory that is similar to both -- should produce conflict.
        m_a, m_b = self._setup_two_active_similar(engine, "conf_a", "conf_b")

        # Third memory similar to both (same embedding as m_a)
        v_new = m_a.embedding  # identical embedding ensures both are above threshold
        assert v_new is not None
        ts = m_a.created_at  # same timestamp -- conflict guaranteed
        m_c = Memory(
            memory_id="conf_c", content="content c", content_hash="hash_c",
            layer="domain", embedding=v_new, created_at=ts, importance=0.5,
        )

        events = engine.ingest(m_c)
        conflict_events = [e for e in events if isinstance(e, ConflictDetectedPayload)]
        assert len(conflict_events) == 1

    def test_conflict_memory_still_stored(self, engine: ContextEngine) -> None:
        m_a, m_b = self._setup_two_active_similar(engine, "cfl_a", "cfl_b")
        assert m_a.embedding is not None
        ts = m_a.created_at
        m_c = Memory(
            memory_id="cfl_c", content="content c", content_hash="hash_c2",
            layer="domain", embedding=m_a.embedding, created_at=ts, importance=0.5,
        )

        engine.ingest(m_c)

        # m_c should be stored even though it triggered a conflict
        fetched = engine.store.get("cfl_c")
        assert fetched.memory_id == "cfl_c"


# ---------------------------------------------------------------------------
# detect_conflict — read-ahead
# ---------------------------------------------------------------------------


class TestDetectConflict:
    def test_no_conflict_returns_none(self, engine: ContextEngine) -> None:
        v0 = np.zeros(DIM, dtype=np.float32)
        v0[0] = 1.0
        m1 = _mem("dc_m1", embedding=v0)
        engine.ingest(m1)

        # Query with orthogonal embedding — should not conflict
        v1 = np.zeros(DIM, dtype=np.float32)
        v1[1] = 1.0
        check = _mem("dc_check", embedding=v1)
        result = engine.detect_conflict(check)
        assert result is None

    def test_conflict_detected_no_side_effects(self, engine: ContextEngine) -> None:
        ts = _utcnow()
        v = _unit_vec(seed=9)
        # Insert two similar memories directly (bypass engine supersession)
        v2 = _unit_vec(seed=10)
        v2_similar = (0.9 * v + 0.1 * v2)
        v2_similar = v2_similar / np.linalg.norm(v2_similar)

        m1 = Memory(memory_id="dcsf_m1", content="c1", content_hash="h1",
                    layer="domain", embedding=v, created_at=ts)
        m2 = Memory(memory_id="dcsf_m2", content="c2", content_hash="h2",
                    layer="domain", embedding=v2_similar, created_at=ts)
        engine.store.upsert(m1)
        engine.store.upsert(m2)

        # detect_conflict should find both above threshold
        check = Memory(memory_id="dcsf_check", content="c3", content_hash="h3",
                       layer="domain", embedding=v, created_at=ts)
        result = engine.detect_conflict(check)
        assert result is not None
        assert isinstance(result, ConflictDetectedPayload)

        # "dcsf_check" should NOT be in the store (detect_conflict is read-only)
        with pytest.raises(VectorStoreNotFoundError):
            engine.store.get("dcsf_check")


# ---------------------------------------------------------------------------
# resolve_supersession
# ---------------------------------------------------------------------------


class TestResolveSupersession:
    def test_explicit_supersession(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=10)
        old = _mem("old_explicit", embedding=v)
        new = _mem("new_explicit", embedding=v)
        engine.ingest(old)
        engine.ingest(new)

        # Manually supersede: m1 -> m2 (even if they're already stored)
        another_old = _mem("another_old", embedding=_unit_vec(seed=99))
        engine.ingest(another_old)
        another_new = _mem("another_new", embedding=_unit_vec(seed=98))
        engine.ingest(another_new)

        events = engine.resolve_supersession("another_old", "another_new", "test")
        assert len(events) == 1
        assert isinstance(events[0], MemorySupersededPayload)

    def test_already_superseded_raises(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=11)
        m1 = _mem("as_old", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        m2 = _mem("as_new", embedding=v, created_at=_utcnow())
        m3 = _mem("as_newer", embedding=_unit_vec(seed=50))

        engine.ingest(m1)
        engine.ingest(m2)  # m1 superseded by m2
        engine.ingest(m3)

        with pytest.raises(AlreadySupersededError):
            engine.resolve_supersession("as_old", "as_newer")

    def test_cycle_detection_raises(self, engine: ContextEngine) -> None:
        m1 = _mem("cycle_a", embedding=_unit_vec(seed=20))
        m2 = _mem("cycle_b", embedding=_unit_vec(seed=21))
        engine.ingest(m1)
        engine.ingest(m2)

        # cycle_a -> cycle_b, then try cycle_b -> cycle_a
        engine.resolve_supersession("cycle_a", "cycle_b")

        with pytest.raises(SupersessionCycleError):
            engine.resolve_supersession("cycle_b", "cycle_a")


# ---------------------------------------------------------------------------
# read_head
# ---------------------------------------------------------------------------


class TestReadHead:
    def test_read_head_no_chain(self, engine: ContextEngine) -> None:
        m = _mem("head_only")
        engine.ingest(m)
        head = engine.read_head("head_only")
        assert head.memory_id == "head_only"

    def test_read_head_follows_chain(self, engine: ContextEngine) -> None:
        v = _unit_vec(seed=30)
        m1 = _mem("rh_m1", embedding=v, created_at=_utcnow() - timedelta(hours=2))
        m2 = _mem("rh_m2", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        m3 = _mem("rh_m3", embedding=v, created_at=_utcnow())

        engine.ingest(m1)
        engine.ingest(m2)
        engine.ingest(m3)

        head = engine.read_head("rh_m1")
        assert head.memory_id == "rh_m3"

    def test_read_head_missing_raises(self, engine: ContextEngine) -> None:
        with pytest.raises(VectorStoreNotFoundError):
            engine.read_head("nonexistent")
