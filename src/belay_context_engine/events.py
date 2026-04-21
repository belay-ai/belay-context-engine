"""
Pydantic v2 event schema models for belay-context-engine.

These models define the *payload* schemas for the five event types that the
context engine emits.  They are intentionally minimal — the envelope fields
(event_id, sequence_number, origin, timestamp_*, schema_version, causally_after,
actor, content_hash) are the consumer's responsibility.  The engine emits typed
payload objects; the consumer wraps them in an envelope.

Event types
-----------
- memory.created     — A new memory was ingested.
- memory.updated     — A memory was patched in-place (cosmetic; prefer
                       memory.superseded for content changes).
- memory.superseded  — A memory was replaced by a newer one via the ADR-001
                       supersession pattern.
- conflict.detected  — Two memories exceed the cosine similarity threshold
                       (>= 0.65) and may contradict each other.  Queued for
                       the user's LLM client to resolve via MCP tools.
- conflict.resolved  — A pending conflict was resolved (user's LLM client
                       wrote a resolution back via ``resolve_conflict`` MCP
                       tool).

Zero-inference guarantee
------------------------
None of these models reference an LLM provider, embed a model call, or require
an API key.  Conflict resolution is deferred entirely to the user's LLM client
via MCP tools.  This is a hard invariant.

Wire format
-----------
Call ``.model_dump()`` on any payload model to get a JSON-serialisable dict
suitable for embedding in an event envelope.  Use ``.model_dump_json()`` for
a serialised string.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

__all__ = [
    "MemoryLayer",
    "ConflictResolution",
    "MemoryCreatedPayload",
    "MemoryUpdatedPayload",
    "MemorySupersededPayload",
    "ConflictDetectedPayload",
    "ConflictResolvedPayload",
]


def _utcnow() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(tz=timezone.utc)


class MemoryLayer(str, Enum):
    """The four context layers of the Belay Protocol memory model.

    - domain:     Long-lived factual knowledge about a person, project, or
                  domain.  Slow to change.
    - workflow:   Procedural knowledge about how someone works: preferences,
                  patterns, tooling choices.  Changes over months.
    - behavioral: Real-time observations about current behaviour, mood, or
                  working state.  Changes over days.
    - artifact:   Content-addressed files, prompts, MCP configs, skill
                  recipes.  Changed by explicit supersession only.
    """

    domain = "domain"
    workflow = "workflow"
    behavioral = "behavioral"
    artifact = "artifact"


class ConflictResolution(str, Enum):
    """How a conflict was resolved."""

    keep_old = "keep_old"
    keep_new = "keep_new"
    supersede = "supersede"   # new explicitly supersedes old
    merge = "merge"           # caller produced a merged memory (written back)
    dismiss = "dismiss"       # flagged as not actually conflicting


# ---------------------------------------------------------------------------
# memory.created
# ---------------------------------------------------------------------------


class MemoryCreatedPayload(BaseModel):
    """Payload for ``memory.created``.

    Emitted when a new memory is ingested via ``ContextEngine.ingest()``.
    """

    memory_id: str = Field(
        max_length=128,
        description="UUIDv7 identifier assigned by the engine."
    )
    content: str = Field(
        min_length=1,
        max_length=65536,
        description="Text content of the memory.",
    )
    content_hash: str = Field(
        max_length=128,
        description="SHA-256 hex digest of the canonical form of the memory "
                    "payload (64 lowercase hex chars).",
    )
    layer: MemoryLayer = Field(
        description="Context layer this memory belongs to.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Free-form classification tags.",
    )
    importance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Importance weight [0, 1].  Default 0.5 per ADR-001.",
    )
    created_at: datetime = Field(
        default_factory=_utcnow,
        description="UTC timestamp of creation.",
    )
    source: str | None = Field(
        default=None,
        max_length=1024,
        description="Optional identifier of the actor that created this "
                    "memory (e.g. 'mcp_client:claude-desktop').",
    )

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# memory.updated
# ---------------------------------------------------------------------------


class MemoryUpdatedPayload(BaseModel):
    """Payload for ``memory.updated``.

    Prefer ``memory.superseded`` for content changes.  Use this only for
    cosmetic patches (tag corrections, importance re-weighting) where creating
    a new memory would be misleading.
    """

    memory_id: str = Field(
        max_length=128,
        description="ID of the memory that was patched.",
    )
    patch: dict[str, Any] = Field(
        description="Partial update applied.  Only the fields present in the "
                    "patch were changed; absent fields retain their prior "
                    "values.",
    )
    updated_at: datetime = Field(
        default_factory=_utcnow,
        description="UTC timestamp of the patch.",
    )

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# memory.superseded
# ---------------------------------------------------------------------------


class MemorySupersededPayload(BaseModel):
    """Payload for ``memory.superseded``.

    Emitted when ADR-001 supersession logic determines that an older memory
    should be replaced by a newer one.  Both memories are retained in the
    event log; only the projection marks ``old_memory_id`` as superseded.
    """

    old_memory_id: str = Field(
        max_length=128,
        description="ID of the memory being replaced.  Still in event log; "
                    "projection marks it superseded.",
    )
    new_memory_id: str = Field(
        max_length=128,
        description="ID of the memory that replaces it.",
    )
    reason: str | None = Field(
        default=None,
        max_length=1024,
        description="Optional human-readable rationale (e.g. "
                    "'cosine similarity 0.82 — newer memory wins by LWW').",
    )
    superseded_at: datetime = Field(
        default_factory=_utcnow,
        description="UTC timestamp of the supersession.",
    )
    similarity_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Cosine similarity between old and new embeddings at "
                    "supersession time, if available.",
    )

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# conflict.detected
# ---------------------------------------------------------------------------


class ConflictDetectedPayload(BaseModel):
    """Payload for ``conflict.detected``.

    Emitted when two memories exceed the cosine similarity threshold but the
    engine cannot deterministically resolve which should supersede the other
    (e.g. equal timestamps, same importance).  The conflict is enqueued for
    resolution by the user's LLM client via the ``list_pending_conflicts`` /
    ``resolve_conflict`` MCP tool pair.

    Zero-inference guarantee: the engine never calls a model to resolve this
    conflict.  It emits the event and stops.  The user's LLM client is
    responsible for draining the conflict queue.
    """

    conflict_id: str = Field(
        max_length=128,
        description="Unique identifier for this conflict instance.",
    )
    memory_id_a: str = Field(
        max_length=128,
        description="First memory in the conflict pair.",
    )
    memory_id_b: str = Field(
        max_length=128,
        description="Second memory in the conflict pair.",
    )
    similarity_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Cosine similarity between the two memory embeddings.",
    )
    detected_at: datetime = Field(
        default_factory=_utcnow,
        description="UTC timestamp when the conflict was detected.",
    )
    context: str | None = Field(
        default=None,
        max_length=1024,
        description="Optional description of the query or operation that "
                    "surfaced this conflict.",
    )

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# conflict.resolved
# ---------------------------------------------------------------------------


class ConflictResolvedPayload(BaseModel):
    """Payload for ``conflict.resolved``.

    Emitted when the user's LLM client writes a resolution back via the
    ``resolve_conflict`` MCP tool.  The engine records the decision and
    applies the appropriate state transition.
    """

    conflict_id: str = Field(
        max_length=128,
        description="ID of the conflict that was resolved.  References "
                    "``ConflictDetectedPayload.conflict_id``.",
    )
    resolution: ConflictResolution = Field(
        description="What action was taken to resolve the conflict.",
    )
    resolved_at: datetime = Field(
        default_factory=_utcnow,
        description="UTC timestamp of resolution.",
    )
    resolved_by: str | None = Field(
        default=None,
        max_length=1024,
        description="Actor that resolved the conflict (e.g. "
                    "'mcp_client:claude-desktop').",
    )
    notes: str | None = Field(
        default=None,
        max_length=65536,
        description="Optional explanation from the resolving actor.",
    )
    resulting_memory_id: str | None = Field(
        default=None,
        max_length=128,
        description="If resolution == 'merge', the ID of the merged memory "
                    "that was written back.  None for other resolution types.",
    )

    @model_validator(mode="after")
    def _validate_merge_has_memory(self) -> "ConflictResolvedPayload":
        if (
            self.resolution == ConflictResolution.merge
            and self.resulting_memory_id is None
        ):
            raise ValueError(
                "resolution='merge' requires resulting_memory_id to be set"
            )
        return self

    model_config = {"frozen": True}
