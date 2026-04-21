"""
VectorStore abstract base class — the pluggable storage interface for
belay-context-engine.

Design rationale
----------------
The engine is storage-agnostic.  Any backend that implements this interface
can be plugged in.  Phase 1 ships SQLite + sqlite-vec; Phase 3 ships pgvector.
Users can also implement their own backends (Qdrant, Pinecone, FAISS, etc.)
without modifying the engine.

Contract invariants
-------------------
All implementations MUST uphold these invariants.  Violation is a bug in the
backend, not the engine.

1. **Embedding dimension consistency**: every memory stored in a given
   VectorStore instance must have the same embedding dimension.  The first
   ``upsert()`` call establishes the dimension; subsequent calls with a
   different dimension MUST raise ``EmbeddingDimensionMismatchError``.

2. **content_hash uniqueness per memory_id**: ``upsert()`` is idempotent on
   (memory_id, content_hash).  Calling ``upsert()`` twice with the same
   ``memory_id`` and identical ``content_hash`` is a no-op.  Calling
   ``upsert()`` with the same ``memory_id`` but a different ``content_hash``
   replaces the stored record (in-place update of an existing memory — used
   by ``context_update`` for cosmetic patches).

3. **Soft-delete semantics**: ``delete()`` marks the memory as inactive in the
   store.  It does NOT remove the record.  Deleted memories are excluded from
   ``search()`` results unless the caller explicitly requests them.  The event
   log (consumer's responsibility) retains the authoritative record.

4. **search() returns active memories only** unless the implementation
   documents otherwise.  "Active" means not soft-deleted and not superseded.
   Superseded memories are excluded from search because they would pollute
   retrieval with stale content.  The ``filter`` parameter allows overriding
   this (e.g. ``filter={"include_superseded": True}`` for chain inspection).

5. **get() returns any memory regardless of active/superseded status**.  The
   engine uses ``get()`` for chain inspection and conflict resolution, where
   it needs the full record including superseded memories.

6. **Exception contract**: backends raise only exceptions from
   ``belay_context_engine.errors``.  They do not expose backend-specific
   exceptions to the engine.  If a backend-specific exception occurs, wrap it
   in the appropriate ``VectorStoreError`` subtype.

Memory data model
-----------------
The ``Memory`` dataclass is defined here for use across the engine, backends,
and algorithm modules.  It is intentionally a plain dataclass (not Pydantic)
to keep the interface lightweight and avoid a Pydantic dependency in the
algorithm module.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .errors import VectorStoreError  # noqa: F401 — re-exported for convenience

__all__ = [
    "Memory",
    "VectorStore",
]


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Memory:
    """A single memory record as stored and retrieved by the VectorStore.

    Fields
    ------
    memory_id:
        Unique identifier.  Should be UUIDv7 in production; UUIDv4 is
        acceptable in tests.
    content:
        Text content of the memory.  1-based constraint enforced by engine.
    content_hash:
        SHA-256 hex digest of the canonical form of the memory payload.
        Used for deduplication.
    layer:
        One of "domain", "workflow", "behavioral", "artifact".
    tags:
        Free-form classification tags.
    importance:
        Float [0, 1].  Default 0.5 per ADR-001.
    embedding:
        The dense vector representation.  Shape: (D,) float32 numpy array.
        Required for similarity search.  May be None if the memory was
        stored without an embedding (unusual; the engine always provides one).
    created_at:
        UTC datetime of initial creation.
    updated_at:
        UTC datetime of last in-place update.  Equals created_at for
        memories that have never been patched.
    superseded_by:
        memory_id of the memory that supersedes this one, if any.
        None = active memory.
    is_active:
        False if soft-deleted.  Superseded memories remain is_active=True
        until they are explicitly deleted; they are just excluded from search.
    source:
        Optional actor identifier.
    metadata:
        Arbitrary JSON-serialisable extra data.  The engine does not inspect
        this field; it is passed through opaquely.
    """

    memory_id: str = field(default_factory=_new_id)
    content: str = ""
    content_hash: str = ""
    layer: str = "domain"
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    embedding: np.ndarray | None = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)
    superseded_by: str | None = None
    is_active: bool = True
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_superseded(self) -> bool:
        """Return True if this memory has been superseded by another."""
        return self.superseded_by is not None


class VectorStore(ABC):
    """Abstract base class for all VectorStore backends.

    Backends must implement the five abstract methods below.  All other
    behaviour is specified by the invariants in this module's docstring.

    Thread safety
    -------------
    Implementations are not required to be thread-safe.  If concurrent access
    is needed, the caller is responsible for synchronisation.  SQLite backends
    should use WAL mode and per-connection instances to minimise contention.

    Error handling
    --------------
    All exceptions from VectorStore methods must be subclasses of
    ``VectorStoreError``.  Backend-specific exceptions (sqlite3.OperationalError,
    psycopg.OperationalError, etc.) must be caught and re-raised as
    ``VectorStoreError`` subclasses.
    """

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[Memory]:
        """Return the ``k`` most similar active memories.

        The similarity metric is cosine similarity.  Implementations that use
        euclidean distance (e.g. some sqlite-vec configurations) must convert
        so that the returned order is cosine-nearest-first.

        Args:
            query_embedding: Dense query vector, shape (D,) float32.
            k: Maximum number of results to return.  Implementations may
               return fewer if fewer than ``k`` active memories exist.
            filter: Optional dict of filter criteria.  The following keys
               are reserved and must be honoured if the backend supports them:

               - ``"layer"``: str or list[str] — restrict to these layers.
               - ``"tags"``: list[str] — restrict to memories having ALL
                 listed tags.
               - ``"include_superseded"``: bool — if True, include superseded
                 memories in results (default False).
               - ``"min_importance"``: float — exclude memories with
                 importance below this threshold.

               Backends may support additional filter keys but must ignore
               (not raise on) unknown keys to allow forward compatibility.

        Returns:
            List of ``Memory`` objects ordered by descending cosine similarity.
            Ties are broken by ``created_at`` descending (newer first).

        Raises:
            VectorStoreError: On any backend failure.
            EmbeddingDimensionMismatchError: If ``query_embedding`` has a
               different dimension than the stored embeddings.
        """
        ...

    @abstractmethod
    def upsert(self, memory: Memory) -> None:
        """Insert or update a memory record.

        Idempotency contract:
        - If ``memory.memory_id`` does not exist: insert.
        - If ``memory.memory_id`` exists with the same ``content_hash``:
          no-op (idempotent).
        - If ``memory.memory_id`` exists with a different ``content_hash``:
          update in-place (used for cosmetic patches via ``context_update``).

        Args:
            memory: The memory to store.  ``memory.embedding`` should be set;
               if None the memory is stored without a vector and will not
               appear in ``search()`` results.

        Raises:
            VectorStoreDuplicateError: If a *different* ``memory_id`` already
               holds the same ``content_hash``.  This signals a content
               collision that the caller (engine) must resolve.
            VectorStoreError: On any other backend failure.
        """
        ...

    @abstractmethod
    def delete(self, memory_id: str) -> None:
        """Soft-delete a memory (marks it inactive in the store).

        Soft-deleted memories:
        - Are excluded from ``search()`` results.
        - Are still returned by ``get()`` (for audit/chain inspection).
        - Are NOT removed from the backend; the event log is the
          authoritative deletion record.

        Args:
            memory_id: ID of the memory to delete.

        Raises:
            VectorStoreNotFoundError: If ``memory_id`` does not exist.
            VectorStoreError: On any other backend failure.
        """
        ...

    @abstractmethod
    def get(self, memory_id: str) -> Memory:
        """Retrieve a single memory by ID.

        Returns the memory regardless of active/superseded status.  This
        is used by the engine for chain inspection and conflict resolution.

        Args:
            memory_id: ID of the memory to retrieve.

        Returns:
            The ``Memory`` object.

        Raises:
            VectorStoreNotFoundError: If ``memory_id`` does not exist.
            VectorStoreError: On any other backend failure.
        """
        ...

    # ------------------------------------------------------------------
    # Optional hooks (concrete implementations may override)
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release any held resources (connections, file handles, etc.).

        The default implementation is a no-op.  Backends with expensive
        resources should override this.  The engine calls ``close()`` when
        it is shut down.
        """
