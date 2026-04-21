"""
Custom exception hierarchy for belay-context-engine.

Design rationale:
- All public exceptions inherit from BelayContextEngineError so callers can
  catch the entire surface with one clause if needed.
- VectorStoreError subtypes let engine code react to storage failures without
  inspecting message strings.
- SupressionError subtypes map directly to the ADR-001 error codes that Belay
  Phase 1 surfaced (E_SUPERSESSION_CYCLE, E_ALREADY_SUPERSEDED).
"""

from __future__ import annotations


class BelayContextEngineError(Exception):
    """Root exception for all belay-context-engine errors."""


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


class CanonicalizationError(BelayContextEngineError):
    """Raised when a value cannot be canonicalized (e.g., contains non-JSON-
    serialisable types after null-key omission and NFC normalisation)."""


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------


class VectorStoreError(BelayContextEngineError):
    """Base class for all VectorStore errors."""


class VectorStoreNotFoundError(VectorStoreError):
    """A requested memory_id does not exist in the store."""

    def __init__(self, memory_id: str) -> None:
        super().__init__(f"Memory not found: {memory_id!r}")
        self.memory_id = memory_id


class VectorStoreDuplicateError(VectorStoreError):
    """Upsert attempted to insert a memory whose content_hash already exists
    under a *different* memory_id.  Callers should inspect the existing memory
    and decide whether to supersede it."""

    def __init__(self, memory_id: str, existing_id: str) -> None:
        super().__init__(
            f"Duplicate content_hash: memory {memory_id!r} conflicts with "
            f"existing memory {existing_id!r}"
        )
        self.memory_id = memory_id
        self.existing_id = existing_id


class VectorStoreConnectionError(VectorStoreError):
    """Backend connection could not be established or was lost."""


class VectorStoreSchemaError(VectorStoreError):
    """Backend schema is missing or incompatible with this library version."""


# ---------------------------------------------------------------------------
# Supersession
# ---------------------------------------------------------------------------


class SupersessionError(BelayContextEngineError):
    """Base class for supersession logic errors."""


class SupersessionCycleError(SupersessionError):
    """A proposed supersession would create a cycle in the chain graph.

    Corresponds to E_SUPERSESSION_CYCLE in the Belay Phase 1 error catalog.
    """

    def __init__(self, old_id: str, new_id: str) -> None:
        super().__init__(
            f"Supersession cycle detected: {old_id!r} -> {new_id!r} would "
            "create a circular chain"
        )
        self.old_id = old_id
        self.new_id = new_id


class AlreadySupersededError(SupersessionError):
    """The memory being superseded is already superseded.

    Corresponds to E_ALREADY_SUPERSEDED in the Belay Phase 1 error catalog.
    """

    def __init__(self, memory_id: str, superseded_by: str) -> None:
        super().__init__(
            f"Memory {memory_id!r} is already superseded by {superseded_by!r}"
        )
        self.memory_id = memory_id
        self.superseded_by = superseded_by


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class EngineError(BelayContextEngineError):
    """Errors raised by ContextEngine that don't fit a more specific subtype."""


class EmbeddingDimensionMismatchError(EngineError):
    """An embedding provided to the engine has a different dimension than the
    one expected by the configured VectorStore."""

    def __init__(self, expected: int, got: int) -> None:
        super().__init__(
            f"Embedding dimension mismatch: expected {expected}, got {got}"
        )
        self.expected = expected
        self.got = got
