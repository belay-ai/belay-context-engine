"""
Unit tests for belay_context_engine.algorithm.

Tests cover the pure-function supersession decision logic:
- Happy path: new memory supersedes an older one (cosine above threshold)
- Reject new: existing memory is newer
- No match: all candidates below threshold
- Empty candidates list
- All identical embeddings
- Threshold boundary conditions
- Chain-head resolution (multiple hops)
- Conflict detection (multiple candidates above threshold)
- LWW tie-breaking by importance
- Cycle detection in chain_head()
- cosine_similarity edge cases (zero vectors, unit vectors, orthogonal)
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from belay_context_engine.algorithm import (
    ACTION_CONFLICT,
    ACTION_NO_MATCH,
    ACTION_REJECT_NEW,
    ACTION_SUPERSEDE_OLD,
    chain_head,
    cosine_similarity,
    supersede_decide,
)
from belay_context_engine.vectorstore import Memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _make_vec(dim: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)  # unit vector


def _make_mem(
    memory_id: str = "m1",
    embedding: np.ndarray | None = None,
    created_at: datetime | None = None,
    importance: float = 0.5,
    superseded_by: str | None = None,
) -> Memory:
    if embedding is None:
        embedding = _make_vec()
    if created_at is None:
        created_at = _utcnow()
    return Memory(
        memory_id=memory_id,
        content="test content",
        content_hash="abc123",
        layer="domain",
        embedding=embedding,
        created_at=created_at,
        importance=importance,
        superseded_by=superseded_by,
    )


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    def test_identical_unit_vectors(self) -> None:
        v = _make_vec(seed=1)
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-6)

    def test_opposite_vectors(self) -> None:
        v = _make_vec(seed=1)
        assert cosine_similarity(v, -v) == pytest.approx(-1.0, abs=1e-6)

    def test_orthogonal_vectors(self) -> None:
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_zero_vector_returns_zero(self) -> None:
        v = np.zeros(4, dtype=np.float32)
        u = _make_vec(seed=1)
        assert cosine_similarity(v, u) == 0.0
        assert cosine_similarity(u, v) == 0.0

    def test_both_zero_returns_zero(self) -> None:
        z = np.zeros(4, dtype=np.float32)
        assert cosine_similarity(z, z) == 0.0

    def test_scaled_vectors_same_similarity(self) -> None:
        v = _make_vec(seed=2)
        assert cosine_similarity(v, v * 10.0) == pytest.approx(1.0, abs=1e-5)

    def test_result_in_range(self) -> None:
        for seed in range(20):
            a = _make_vec(seed=seed)
            b = _make_vec(seed=seed + 100)
            sim = cosine_similarity(a, b)
            assert -1.0 <= sim <= 1.0


# ---------------------------------------------------------------------------
# chain_head
# ---------------------------------------------------------------------------


class TestChainHead:
    def test_already_head(self) -> None:
        m = _make_mem("m1")
        store = {"m1": m}
        assert chain_head(m, store).memory_id == "m1"

    def test_one_hop(self) -> None:
        m1 = _make_mem("m1", superseded_by="m2")
        m2 = _make_mem("m2")
        store = {"m1": m1, "m2": m2}
        assert chain_head(m1, store).memory_id == "m2"

    def test_two_hops(self) -> None:
        m1 = _make_mem("m1", superseded_by="m2")
        m2 = _make_mem("m2", superseded_by="m3")
        m3 = _make_mem("m3")
        store = {"m1": m1, "m2": m2, "m3": m3}
        assert chain_head(m1, store).memory_id == "m3"

    def test_cycle_raises_runtime_error(self) -> None:
        m1 = _make_mem("m1", superseded_by="m2")
        m2 = _make_mem("m2", superseded_by="m1")
        store = {"m1": m1, "m2": m2}
        with pytest.raises(RuntimeError, match="cycle"):
            chain_head(m1, store)

    def test_missing_link_raises_key_error(self) -> None:
        m1 = _make_mem("m1", superseded_by="missing")
        store = {"m1": m1}
        with pytest.raises(KeyError):
            chain_head(m1, store)


# ---------------------------------------------------------------------------
# supersede_decide — no_match
# ---------------------------------------------------------------------------


class TestNoMatch:
    def test_empty_candidates(self) -> None:
        new = _make_mem("new", embedding=_make_vec(seed=0))
        decision = supersede_decide(candidates=[], new_memory=new)
        assert decision.action == ACTION_NO_MATCH

    def test_all_below_threshold(self) -> None:
        # Create candidates with orthogonal embeddings (similarity ~0)
        v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

        new = _make_mem("new", embedding=v0)
        c1 = _make_mem("c1", embedding=v1)
        c2 = _make_mem("c2", embedding=v2)

        decision = supersede_decide(candidates=[c1, c2], new_memory=new)
        assert decision.action == ACTION_NO_MATCH

    def test_threshold_boundary_below(self) -> None:
        # Similarity exactly at 0.64 (below default 0.65 threshold)
        base = np.array([1.0, 0.0], dtype=np.float32)
        # Angle that gives cos ~0.64
        angle = np.arccos(0.64)
        other = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)

        new = _make_mem("new", embedding=base)
        cand = _make_mem("c1", embedding=other)

        sim = cosine_similarity(base, other)
        assert sim < 0.65, f"Expected sim < 0.65 but got {sim}"
        decision = supersede_decide(candidates=[cand], new_memory=new)
        assert decision.action == ACTION_NO_MATCH


# ---------------------------------------------------------------------------
# supersede_decide — supersede_old (happy path)
# ---------------------------------------------------------------------------


class TestSupersededOld:
    def test_new_is_newer_wins(self) -> None:
        v = _make_vec(seed=1)
        old_time = _utcnow() - timedelta(hours=1)
        new_time = _utcnow()

        old = _make_mem("old", embedding=v, created_at=old_time)
        new = _make_mem("new", embedding=v, created_at=new_time)

        decision = supersede_decide(candidates=[old], new_memory=new)
        assert decision.action == ACTION_SUPERSEDE_OLD
        assert decision.superseded_memory_id == "old"
        assert decision.similarity_score == pytest.approx(1.0, abs=1e-5)

    def test_reason_contains_similarity(self) -> None:
        v = _make_vec(seed=2)
        old = _make_mem("old", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        new = _make_mem("new", embedding=v, created_at=_utcnow())

        decision = supersede_decide(candidates=[old], new_memory=new)
        # Reason should mention cosine similarity (a float value in the string)
        assert "cosine similarity" in decision.reason
        assert "threshold" in decision.reason

    def test_winning_memory_id_is_new(self) -> None:
        v = _make_vec(seed=3)
        old = _make_mem("old", embedding=v, created_at=_utcnow() - timedelta(hours=1))
        new = _make_mem("new", embedding=v, created_at=_utcnow())

        decision = supersede_decide(
            candidates=[old], new_memory=new, new_memory_id="new"
        )
        assert decision.winning_memory_id == "new"


# ---------------------------------------------------------------------------
# supersede_decide — reject_new
# ---------------------------------------------------------------------------


class TestRejectNew:
    def test_existing_is_newer_wins(self) -> None:
        v = _make_vec(seed=4)
        new_time = _utcnow() - timedelta(hours=1)  # "new" is actually older
        existing_time = _utcnow()

        existing = _make_mem("existing", embedding=v, created_at=existing_time)
        new = _make_mem("new", embedding=v, created_at=new_time)

        decision = supersede_decide(candidates=[existing], new_memory=new)
        assert decision.action == ACTION_REJECT_NEW
        assert decision.winning_memory_id == "existing"


# ---------------------------------------------------------------------------
# supersede_decide — LWW tie-breaking by importance
# ---------------------------------------------------------------------------


class TestLWWImportanceTieBreak:
    def test_equal_timestamps_new_higher_importance_wins(self) -> None:
        ts = _utcnow()
        v = _make_vec(seed=5)

        existing = _make_mem("existing", embedding=v, created_at=ts, importance=0.3)
        new = _make_mem("new", embedding=v, created_at=ts, importance=0.9)

        decision = supersede_decide(candidates=[existing], new_memory=new)
        assert decision.action == ACTION_SUPERSEDE_OLD

    def test_equal_timestamps_existing_higher_importance_wins(self) -> None:
        ts = _utcnow()
        v = _make_vec(seed=6)

        existing = _make_mem("existing", embedding=v, created_at=ts, importance=0.9)
        new = _make_mem("new", embedding=v, created_at=ts, importance=0.3)

        decision = supersede_decide(candidates=[existing], new_memory=new)
        assert decision.action == ACTION_REJECT_NEW

    def test_equal_timestamps_equal_importance_new_wins(self) -> None:
        # All-equal: conservative LWW — new memory wins
        ts = _utcnow()
        v = _make_vec(seed=7)

        existing = _make_mem("existing", embedding=v, created_at=ts, importance=0.5)
        new = _make_mem("new", embedding=v, created_at=ts, importance=0.5)

        decision = supersede_decide(candidates=[existing], new_memory=new)
        assert decision.action == ACTION_SUPERSEDE_OLD


# ---------------------------------------------------------------------------
# supersede_decide — conflict
# ---------------------------------------------------------------------------


class TestConflict:
    def _two_conflicting_candidates(self) -> tuple[Memory, Memory, Memory]:
        """Return (new, candidate_a, candidate_b) where both candidates are
        above threshold vs new."""
        new_vec = _make_vec(seed=10)
        ts = _utcnow()

        # Both candidates very similar to new_vec (cosine ≈ 1.0 with new_vec)
        # but same timestamp so neither is clearly the winner — multiple heads
        cand_a = _make_mem("a", embedding=new_vec, created_at=ts, importance=0.5)
        cand_b_vec = new_vec * 0.9999 + np.array([0.001, 0.0, 0.0, 0.0], dtype=np.float32)
        cand_b_vec = cand_b_vec / np.linalg.norm(cand_b_vec)
        cand_b = _make_mem("b", embedding=cand_b_vec, created_at=ts, importance=0.5)
        new = _make_mem("new", embedding=new_vec, created_at=ts, importance=0.5)
        return new, cand_a, cand_b

    def test_multiple_candidates_above_threshold_is_conflict(self) -> None:
        new, cand_a, cand_b = self._two_conflicting_candidates()
        decision = supersede_decide(candidates=[cand_a, cand_b], new_memory=new)
        assert decision.action == ACTION_CONFLICT

    def test_conflict_includes_memory_ids(self) -> None:
        new, cand_a, cand_b = self._two_conflicting_candidates()
        decision = supersede_decide(candidates=[cand_a, cand_b], new_memory=new)
        assert len(decision.conflict_memory_ids) >= 2
        assert "a" in decision.conflict_memory_ids
        assert "b" in decision.conflict_memory_ids


# ---------------------------------------------------------------------------
# supersede_decide — chain-head resolution
# ---------------------------------------------------------------------------


class TestChainHeadResolution:
    def test_superseded_candidate_resolves_to_head(self) -> None:
        """A superseded candidate should resolve to its chain head.

        If the chain head is active and the new memory is newer, it should
        supersede the head — not the stale ancestor.
        """
        v = _make_vec(seed=20)
        ts_old = _utcnow() - timedelta(hours=2)
        ts_mid = _utcnow() - timedelta(hours=1)
        ts_new = _utcnow()

        # Chain: m1 (superseded by m2)
        m1 = _make_mem("m1", embedding=v, created_at=ts_old, superseded_by="m2")
        m2 = _make_mem("m2", embedding=v, created_at=ts_mid)  # current head
        new = _make_mem("new", embedding=v, created_at=ts_new)

        store = {"m1": m1, "m2": m2}

        decision = supersede_decide(
            candidates=[m1],  # VectorStore may return the stale m1
            new_memory=new,
            store=store,
        )
        # The engine should target m2 (the chain head), not m1
        assert decision.action == ACTION_SUPERSEDE_OLD
        assert decision.superseded_memory_id == "m2"


# ---------------------------------------------------------------------------
# supersede_decide — invalid inputs
# ---------------------------------------------------------------------------


class TestInvalidInputs:
    def test_no_embedding_raises(self) -> None:
        # Build a Memory with embedding explicitly set to None (bypass _make_mem helper)
        new = Memory(
            memory_id="new",
            content="test",
            content_hash="abc",
            layer="domain",
            embedding=None,
        )
        with pytest.raises(ValueError, match="embedding"):
            supersede_decide(candidates=[], new_memory=new)

    def test_threshold_zero_raises(self) -> None:
        new = _make_mem("new", embedding=_make_vec())
        with pytest.raises(ValueError, match="threshold"):
            supersede_decide(candidates=[], new_memory=new, threshold=0.0)

    def test_threshold_above_one_raises(self) -> None:
        new = _make_mem("new", embedding=_make_vec())
        with pytest.raises(ValueError, match="threshold"):
            supersede_decide(candidates=[], new_memory=new, threshold=1.1)

    def test_candidates_with_no_embedding_skipped(self) -> None:
        new = _make_mem("new", embedding=_make_vec(seed=30))
        # A candidate with no embedding should be skipped (not crash)
        no_emb = Memory(
            memory_id="no_emb",
            content="test",
            content_hash="abc",
            layer="domain",
            embedding=None,
        )
        decision = supersede_decide(candidates=[no_emb], new_memory=new)
        assert decision.action == ACTION_NO_MATCH


# ---------------------------------------------------------------------------
# supersede_decide — all identical embeddings
# ---------------------------------------------------------------------------


class TestAllIdentical:
    def test_all_identical_single_candidate(self) -> None:
        """Single candidate with identical embedding — LWW decides."""
        v = _make_vec(seed=40)
        ts_old = _utcnow() - timedelta(hours=1)
        ts_new = _utcnow()

        existing = _make_mem("existing", embedding=v, created_at=ts_old)
        new = _make_mem("new", embedding=v, created_at=ts_new)

        decision = supersede_decide(candidates=[existing], new_memory=new)
        assert decision.action == ACTION_SUPERSEDE_OLD

    def test_all_identical_multiple_candidates_at_same_ts_conflict(self) -> None:
        """Multiple identical candidates at same timestamp = conflict."""
        v = _make_vec(seed=41)
        ts = _utcnow()

        c1 = _make_mem("c1", embedding=v, created_at=ts)
        c2 = _make_mem("c2", embedding=v, created_at=ts)
        new = _make_mem("new", embedding=v, created_at=ts)

        decision = supersede_decide(candidates=[c1, c2], new_memory=new)
        assert decision.action == ACTION_CONFLICT
