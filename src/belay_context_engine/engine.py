"""
ContextEngine — the wrapped supersession engine with pluggable VectorStore.

This class ties together the pure algorithm (``algorithm.py``), the event
schema (``events.py``), and a VectorStore backend into a coherent ingestion
pipeline.  Callers who only need the pure algorithm can import
``supersede_decide`` directly from ``algorithm.py`` without instantiating this
class.

Zero-inference guarantee
------------------------
``ContextEngine`` never calls a model, never imports an LLM SDK, and holds no
API keys.  Conflict detection (``detect_conflict``) surfaces conflicts as
``ConflictDetectedPayload`` objects.  Resolution is the caller's
responsibility via MCP tools.

Event emission
--------------
The engine does not persist events — that is the consumer's responsibility.
Instead, ``ingest()`` and ``resolve_supersession()`` return lists of event
payload objects.  The consumer (Belay Phase 1 binary) writes them to its
event log.

Usage
-----
>>> from belay_context_engine import ContextEngine, Memory
>>> from belay_context_engine.backends.sqlite_vec import SQLiteVecStore
>>>
>>> store = SQLiteVecStore.create_in_memory(embedding_dim=384)
>>> engine = ContextEngine(store=store)
>>>
>>> import numpy as np
>>> mem = Memory(
...     memory_id="01J9...",
...     content="The database password is rotated monthly.",
...     layer="domain",
...     embedding=np.random.randn(384).astype(np.float32),
... )
>>> events = engine.ingest(mem)
>>> print(events)
[MemoryCreatedPayload(...)]
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .algorithm import (
    ACTION_CONFLICT,
    ACTION_NO_MATCH,
    ACTION_REJECT_NEW,
    ACTION_SUPERSEDE_OLD,
    DEFAULT_THRESHOLD,
    SupersessionDecision,
    supersede_decide,
)
from .errors import (
    AlreadySupersededError,
    BelayContextEngineError,
    SupersessionCycleError,
    VectorStoreNotFoundError,
)
from .events import (
    ConflictDetectedPayload,
    ConflictResolvedPayload,
    ConflictResolution,
    MemoryCreatedPayload,
    MemoryLayer,
    MemorySupersededPayload,
)
from .hashing import content_hash
from .vectorstore import Memory, VectorStore

__all__ = ["ContextEngine"]


def _new_id() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


class ContextEngine:
    """Wrapped supersession engine with pluggable VectorStore.

    Parameters
    ----------
    store:
        The VectorStore backend.  The engine delegates all storage operations
        to this object.
    threshold:
        Cosine similarity threshold for supersession detection.  Default 0.65
        per ADR-001.  Memories whose embeddings are more similar than this are
        considered potential duplicates or contradictions.
    search_k_multiplier:
        How many candidates to retrieve from the store per ingest call, as a
        multiple of the effective ``k`` (currently fixed at 1 — the engine
        retrieves ``search_k_multiplier * 10`` candidates).  Higher values
        reduce false negatives at the cost of more comparisons.
    """

    def __init__(
        self,
        store: VectorStore,
        threshold: float = DEFAULT_THRESHOLD,
        search_k_multiplier: int = 3,
    ) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self._store = store
        self._threshold = threshold
        self._search_k = search_k_multiplier * 10

    @property
    def store(self) -> VectorStore:
        """The underlying VectorStore."""
        return self._store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, memory: Memory) -> list[Any]:
        """Ingest a memory, running supersession detection.

        This is the primary entry point.  The caller provides a ``Memory``
        with ``embedding`` set.  The engine:

        1. Retrieves the top-K most similar active memories from the store.
        2. Calls ``supersede_decide()`` to determine the outcome.
        3. Applies the outcome (upserts/marks superseded) to the store.
        4. Returns a list of event payload objects (not yet written to log).

        Args:
            memory: The memory to ingest.  Must have ``embedding`` set.
                ``memory_id`` and ``content_hash`` are auto-assigned if empty.

        Returns:
            List of event payload objects.  May contain:
            - ``MemoryCreatedPayload`` (always, when a new memory is stored)
            - ``MemorySupersededPayload`` (if an old memory was superseded)
            - ``ConflictDetectedPayload`` (if a conflict could not be resolved)

            Empty list only if the memory is rejected as a duplicate
            (action == "reject_new").

        Raises:
            ValueError: If ``memory.embedding`` is None.
            VectorStoreError: On storage backend failure.
        """
        if memory.embedding is None:
            raise ValueError("memory.embedding must not be None for ingest")

        # Assign IDs if not provided
        if not memory.memory_id:
            memory = self._with_id(memory)
        if not memory.content_hash:
            memory = self._with_hash(memory)

        # Re-assert post-reassignment: _with_id/_with_hash only mutate
        # memory_id/content_hash and never clear the embedding.  The assert
        # re-establishes the non-None invariant for the static checker after
        # the dataclass replace() calls above.
        assert memory.embedding is not None

        # Retrieve candidates
        candidates = self._store.search(
            query_embedding=memory.embedding,
            k=self._search_k,
        )

        # Build store snapshot for chain walking
        store_snapshot: dict[str, Memory] = {
            c.memory_id: c for c in candidates
        }

        # Run the pure algorithm
        decision = supersede_decide(
            candidates=candidates,
            new_memory=memory,
            threshold=self._threshold,
            new_memory_id=memory.memory_id,
            store=store_snapshot,
        )

        return self._apply_decision(memory, decision)

    def detect_conflict(self, memory: Memory) -> ConflictDetectedPayload | None:
        """Check whether a memory conflicts with existing memories.

        Performs the same retrieval and threshold comparison as ``ingest()``
        but does NOT write anything to the store.  Useful for read-ahead
        conflict checking before committing.

        Args:
            memory: The memory to check.  Must have ``embedding`` set.

        Returns:
            ``ConflictDetectedPayload`` if a conflict is detected, else None.

        Raises:
            ValueError: If ``memory.embedding`` is None.
        """
        if memory.embedding is None:
            raise ValueError("memory.embedding must not be None")

        candidates = self._store.search(
            query_embedding=memory.embedding,
            k=self._search_k,
        )
        store_snapshot: dict[str, Memory] = {
            c.memory_id: c for c in candidates
        }
        decision = supersede_decide(
            candidates=candidates,
            new_memory=memory,
            threshold=self._threshold,
            new_memory_id=memory.memory_id or "<check>",
            store=store_snapshot,
        )

        if decision.action == ACTION_CONFLICT:
            return ConflictDetectedPayload(
                conflict_id=_new_id(),
                memory_id_a=decision.conflict_memory_ids[0],
                memory_id_b=decision.conflict_memory_ids[1]
                if len(decision.conflict_memory_ids) > 1
                else decision.conflict_memory_ids[0],
                similarity_score=decision.similarity_score or 0.0,
                context="detect_conflict() read-ahead check",
            )
        return None

    def resolve_supersession(
        self,
        old_memory_id: str,
        new_memory_id: str,
        reason: str | None = None,
    ) -> list[Any]:
        """Explicitly supersede one memory with another.

        Corresponds to ``context_supersede`` in the Belay Phase 1 MCP tool
        catalog.  Callers who have already identified which memory should
        supersede which can call this directly, bypassing the automatic
        detection in ``ingest()``.

        Args:
            old_memory_id: The memory to be superseded.
            new_memory_id: The memory that replaces it.
            reason: Optional human-readable rationale.

        Returns:
            List containing one ``MemorySupersededPayload``.

        Raises:
            AlreadySupersededError: If ``old_memory_id`` is already superseded.
            SupersessionCycleError: If the supersession would create a cycle.
            VectorStoreNotFoundError: If either memory_id does not exist.
        """
        old_mem = self._store.get(old_memory_id)
        new_mem = self._store.get(new_memory_id)

        if old_mem.superseded_by is not None:
            raise AlreadySupersededError(old_memory_id, old_mem.superseded_by)

        # Cycle detection: new_mem must not already be in old_mem's ancestry
        # (i.e. old_memory_id must not appear in new_mem's chain)
        self._check_no_cycle(old_memory_id, new_memory_id)

        # Mark old memory as superseded
        old_mem.superseded_by = new_memory_id
        self._store.upsert(old_mem)

        payload = MemorySupersededPayload(
            old_memory_id=old_memory_id,
            new_memory_id=new_memory_id,
            reason=reason,
            superseded_at=_utcnow(),
        )
        return [payload]

    def read_head(self, root_memory_id: str) -> Memory:
        """Walk a supersession chain and return the current head.

        Args:
            root_memory_id: Starting point of the chain walk.

        Returns:
            The head ``Memory`` (``superseded_by is None``).

        Raises:
            VectorStoreNotFoundError: If ``root_memory_id`` does not exist.
            RuntimeError: If a cycle is detected in the chain.
        """
        root = self._store.get(root_memory_id)
        visited: set[str] = {root.memory_id}

        current = root
        while current.superseded_by is not None:
            next_id = current.superseded_by
            if next_id in visited:
                raise RuntimeError(
                    f"Supersession cycle detected at {next_id!r}"
                )
            visited.add(next_id)
            if len(visited) > 1000:
                raise RuntimeError("Supersession chain exceeds 1000 nodes")
            current = self._store.get(next_id)

        return current

    def close(self) -> None:
        """Release VectorStore resources."""
        self._store.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_decision(
        self,
        memory: Memory,
        decision: SupersessionDecision,
    ) -> list[Any]:
        """Translate a SupersessionDecision into store mutations + event list."""
        events: list[Any] = []

        if decision.action == ACTION_NO_MATCH:
            # Fresh memory — no conflict, no supersession
            self._store.upsert(memory)
            events.append(
                MemoryCreatedPayload(
                    memory_id=memory.memory_id,
                    content=memory.content,
                    content_hash=memory.content_hash,
                    layer=MemoryLayer(memory.layer),
                    tags=memory.tags,
                    importance=memory.importance,
                    created_at=memory.created_at,
                    source=memory.source,
                )
            )

        elif decision.action == ACTION_SUPERSEDE_OLD:
            # New memory supersedes an existing one
            assert decision.superseded_memory_id is not None
            old_mem = self._store.get(decision.superseded_memory_id)
            old_mem.superseded_by = memory.memory_id
            self._store.upsert(old_mem)
            self._store.upsert(memory)

            events.append(
                MemoryCreatedPayload(
                    memory_id=memory.memory_id,
                    content=memory.content,
                    content_hash=memory.content_hash,
                    layer=MemoryLayer(memory.layer),
                    tags=memory.tags,
                    importance=memory.importance,
                    created_at=memory.created_at,
                    source=memory.source,
                )
            )
            events.append(
                MemorySupersededPayload(
                    old_memory_id=decision.superseded_memory_id,
                    new_memory_id=memory.memory_id,
                    reason=decision.reason,
                    similarity_score=decision.similarity_score,
                )
            )

        elif decision.action == ACTION_REJECT_NEW:
            # Existing memory is more recent — discard the new one silently
            # No events emitted: the new memory is a duplicate and not stored.
            pass

        elif decision.action == ACTION_CONFLICT:
            # Multiple candidates conflict — store the new memory anyway
            # (it may be the resolution to an old conflict) but emit a
            # conflict.detected event for the queue.
            self._store.upsert(memory)
            events.append(
                MemoryCreatedPayload(
                    memory_id=memory.memory_id,
                    content=memory.content,
                    content_hash=memory.content_hash,
                    layer=MemoryLayer(memory.layer),
                    tags=memory.tags,
                    importance=memory.importance,
                    created_at=memory.created_at,
                    source=memory.source,
                )
            )
            events.append(
                ConflictDetectedPayload(
                    conflict_id=_new_id(),
                    memory_id_a=decision.conflict_memory_ids[0],
                    memory_id_b=decision.conflict_memory_ids[1]
                    if len(decision.conflict_memory_ids) > 1
                    else decision.conflict_memory_ids[0],
                    similarity_score=decision.similarity_score or 0.0,
                    context=f"auto-detected during ingest of {memory.memory_id}",
                )
            )

        return events

    def _with_id(self, memory: Memory) -> Memory:
        """Return a copy of ``memory`` with a new UUID assigned."""
        from dataclasses import replace
        return replace(memory, memory_id=_new_id())

    def _with_hash(self, memory: Memory) -> Memory:
        """Return a copy of ``memory`` with content_hash computed."""
        from dataclasses import replace
        h = content_hash({"content": memory.content, "layer": memory.layer})
        return replace(memory, content_hash=h)

    def _check_no_cycle(self, old_id: str, new_id: str) -> None:
        """Raise SupersessionCycleError if new_id appears in old_id's ancestry.

        Walks the chain backwards from old_id.  If new_id is already an
        ancestor of old_id, linking old_id -> new_id would create a cycle.
        """
        visited: set[str] = set()
        current_id: str | None = new_id
        while current_id is not None:
            if current_id == old_id:
                raise SupersessionCycleError(old_id, new_id)
            if current_id in visited:
                break  # cycle in existing chain — storage bug, not our problem here
            visited.add(current_id)
            if len(visited) > 1000:
                break
            try:
                mem = self._store.get(current_id)
                current_id = mem.superseded_by
            except VectorStoreNotFoundError:
                break
