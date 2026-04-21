"""
Unit tests for belay_context_engine.events (Pydantic v2 schema validation).

Tests cover:
- Valid construction for each event type
- Required field enforcement
- Field type validation (Pydantic raises on wrong types)
- Enum validation (MemoryLayer, ConflictResolution)
- ConflictResolvedPayload.merge requires resulting_memory_id
- Frozen model immutability
- model_dump() produces correct JSON-serialisable dict
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from belay_context_engine.events import (
    ConflictDetectedPayload,
    ConflictResolution,
    ConflictResolvedPayload,
    MemoryCreatedPayload,
    MemoryLayer,
    MemorySupersededPayload,
    MemoryUpdatedPayload,
)


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# MemoryLayer enum
# ---------------------------------------------------------------------------


class TestMemoryLayer:
    def test_valid_values(self) -> None:
        for val in ("domain", "workflow", "behavioral", "artifact"):
            assert MemoryLayer(val).value == val

    def test_invalid_raises(self) -> None:
        with pytest.raises(ValueError):
            MemoryLayer("unknown")


# ---------------------------------------------------------------------------
# MemoryCreatedPayload
# ---------------------------------------------------------------------------


class TestMemoryCreatedPayload:
    def test_minimal_valid(self) -> None:
        p = MemoryCreatedPayload(
            memory_id="m1",
            content="test content",
            content_hash="abc" * 21 + "a",  # 64 chars
            layer=MemoryLayer.domain,
        )
        assert p.memory_id == "m1"
        assert p.layer == MemoryLayer.domain
        assert p.importance == 0.5  # default
        assert p.tags == []

    def test_importance_bounds(self) -> None:
        with pytest.raises(ValidationError):
            MemoryCreatedPayload(
                memory_id="m1",
                content="x",
                content_hash="x" * 64,
                layer=MemoryLayer.domain,
                importance=1.5,
            )

    def test_content_must_not_be_empty(self) -> None:
        with pytest.raises(ValidationError):
            MemoryCreatedPayload(
                memory_id="m1",
                content="",
                content_hash="x" * 64,
                layer=MemoryLayer.domain,
            )

    def test_model_dump_serialisable(self) -> None:
        import json
        p = MemoryCreatedPayload(
            memory_id="m1",
            content="hello",
            content_hash="a" * 64,
            layer=MemoryLayer.workflow,
        )
        d = p.model_dump()
        json.dumps(d, default=str)  # should not raise

    def test_frozen_immutable(self) -> None:
        p = MemoryCreatedPayload(
            memory_id="m1",
            content="hello",
            content_hash="a" * 64,
            layer=MemoryLayer.domain,
        )
        with pytest.raises(Exception):
            p.memory_id = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# MemoryUpdatedPayload
# ---------------------------------------------------------------------------


class TestMemoryUpdatedPayload:
    def test_valid(self) -> None:
        p = MemoryUpdatedPayload(memory_id="m1", patch={"importance": 0.8})
        assert p.memory_id == "m1"
        assert p.patch == {"importance": 0.8}

    def test_missing_required_fields_raise(self) -> None:
        with pytest.raises(ValidationError):
            MemoryUpdatedPayload(patch={"x": 1})  # type: ignore[call-arg]  # missing memory_id


# ---------------------------------------------------------------------------
# MemorySupersededPayload
# ---------------------------------------------------------------------------


class TestMemorySupersededPayload:
    def test_valid(self) -> None:
        p = MemorySupersededPayload(old_memory_id="m1", new_memory_id="m2")
        assert p.old_memory_id == "m1"
        assert p.new_memory_id == "m2"
        assert p.reason is None
        assert p.similarity_score is None

    def test_similarity_out_of_range_raises(self) -> None:
        with pytest.raises(ValidationError):
            MemorySupersededPayload(
                old_memory_id="m1",
                new_memory_id="m2",
                similarity_score=1.5,
            )

    def test_with_all_optional_fields(self) -> None:
        p = MemorySupersededPayload(
            old_memory_id="m1",
            new_memory_id="m2",
            reason="test reason",
            similarity_score=0.82,
        )
        assert p.similarity_score == pytest.approx(0.82)
        assert p.reason == "test reason"


# ---------------------------------------------------------------------------
# ConflictDetectedPayload
# ---------------------------------------------------------------------------


class TestConflictDetectedPayload:
    def test_valid(self) -> None:
        p = ConflictDetectedPayload(
            conflict_id="c1",
            memory_id_a="m1",
            memory_id_b="m2",
            similarity_score=0.75,
        )
        assert p.conflict_id == "c1"
        assert p.similarity_score == pytest.approx(0.75)

    def test_similarity_must_be_in_range(self) -> None:
        with pytest.raises(ValidationError):
            ConflictDetectedPayload(
                conflict_id="c1",
                memory_id_a="m1",
                memory_id_b="m2",
                similarity_score=2.0,
            )

    def test_default_detected_at_set(self) -> None:
        p = ConflictDetectedPayload(
            conflict_id="c1",
            memory_id_a="m1",
            memory_id_b="m2",
            similarity_score=0.7,
        )
        assert p.detected_at is not None
        assert p.detected_at.tzinfo is not None


# ---------------------------------------------------------------------------
# ConflictResolvedPayload
# ---------------------------------------------------------------------------


class TestConflictResolvedPayload:
    def test_valid_keep_old(self) -> None:
        p = ConflictResolvedPayload(
            conflict_id="c1",
            resolution=ConflictResolution.keep_old,
        )
        assert p.resolution == ConflictResolution.keep_old

    def test_valid_keep_new(self) -> None:
        p = ConflictResolvedPayload(
            conflict_id="c1",
            resolution=ConflictResolution.keep_new,
        )
        assert p.resolution == ConflictResolution.keep_new

    def test_valid_dismiss(self) -> None:
        p = ConflictResolvedPayload(
            conflict_id="c1",
            resolution=ConflictResolution.dismiss,
        )
        assert p.resulting_memory_id is None

    def test_merge_requires_resulting_memory_id(self) -> None:
        with pytest.raises(ValidationError, match="resulting_memory_id"):
            ConflictResolvedPayload(
                conflict_id="c1",
                resolution=ConflictResolution.merge,
                resulting_memory_id=None,
            )

    def test_merge_with_resulting_memory_id_valid(self) -> None:
        p = ConflictResolvedPayload(
            conflict_id="c1",
            resolution=ConflictResolution.merge,
            resulting_memory_id="merged_m",
        )
        assert p.resulting_memory_id == "merged_m"

    def test_model_dump_roundtrip(self) -> None:
        import json
        p = ConflictResolvedPayload(
            conflict_id="c1",
            resolution=ConflictResolution.supersede,
            resolved_by="mcp_client:claude-desktop",
            notes="User chose the newer memory.",
        )
        d = p.model_dump()
        json.dumps(d, default=str)  # should not raise
        assert d["resolution"] == ConflictResolution.supersede


# ---------------------------------------------------------------------------
# ConflictResolution enum
# ---------------------------------------------------------------------------


class TestConflictResolutionEnum:
    def test_all_values(self) -> None:
        for val in ("keep_old", "keep_new", "supersede", "merge", "dismiss"):
            assert ConflictResolution(val).value == val
