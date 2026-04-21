"""
Pure-function supersession decision logic — the ADR-001 deterministic core.

This module contains no I/O, no storage calls, and no LLM calls.  Every
function is a pure transformation from inputs to outputs.  Callers who
already have their own retrieval pipeline can import these functions directly
without instantiating ``ContextEngine``.

Algorithm overview (ADR-001 Phase 2 — extracted)
-------------------------------------------------
Given a new memory (with embedding) and a list of candidate memories retrieved
from the VectorStore:

1. **Cosine similarity filter**: retain candidates whose cosine similarity to
   the new memory exceeds ``threshold`` (default 0.65).  Candidates below the
   threshold are not semantically close enough to be considered duplicates or
   contradictions.

2. **Chain inspection**: for each surviving candidate, walk its supersession
   chain to find the head (the most recent non-superseded version).  This
   prevents the engine from superseding an already-superseded memory — the
   intent is to supersede the *current* head, not a stale ancestor.

3. **LWW (Last-Write-Wins) selection**: among the remaining candidates (those
   above the threshold whose chain head is active), find the one with the
   highest cosine similarity.  If it is strictly older than the new memory,
   the new memory wins and the old one is superseded.  If it is strictly newer,
   the old one wins and the new memory is a no-op duplicate.  If timestamps
   are equal (rare, but possible in batch ingestion), ``importance`` breaks the
   tie; higher importance wins.  If both importance values are also equal, the
   new memory wins (conservative — write-behind supersession is always
   recoverable).

4. **Conflict detection**: if more than one candidate exceeds the threshold and
   they cannot be reduced to a clear LWW winner (e.g. conflicting content with
   similar timestamps and importances), the engine emits ``conflict.detected``
   and defers resolution to the user's LLM client.  The engine never calls a
   model to resolve conflicts.

Decision outcomes
-----------------
``SupersessionDecision`` is a dataclass that wraps the outcome.  Possible
``action`` values:

- ``"supersede_old"``: the new memory supersedes the best-matching candidate.
- ``"reject_new"``:    the candidate is newer/more important; the new memory
                       is a duplicate and should be discarded.
- ``"no_match"``:      no candidate exceeded the threshold; ingest the new
                       memory as a fresh record.
- ``"conflict"``:      multiple candidates exceeded the threshold and the
                       engine cannot deterministically resolve the conflict.
                       The caller should emit ``conflict.detected`` and enqueue
                       for user resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .vectorstore import Memory

__all__ = [
    "SupersessionDecision",
    "supersede_decide",
    "cosine_similarity",
    "chain_head",
]

# Default threshold from ADR-001 / Phase 1 Blueprint §7.4
DEFAULT_THRESHOLD: float = 0.65

# Valid action strings
ACTION_SUPERSEDE_OLD = "supersede_old"
ACTION_REJECT_NEW = "reject_new"
ACTION_NO_MATCH = "no_match"
ACTION_CONFLICT = "conflict"


@dataclass(frozen=True)
class SupersessionDecision:
    """The outcome of ``supersede_decide()``.

    Attributes
    ----------
    action:
        One of "supersede_old", "reject_new", "no_match", "conflict".
    winning_memory_id:
        The memory_id of the memory that should be considered authoritative
        after this decision.  For "supersede_old" this is the *new* memory's
        id (the caller should assign it).  For "reject_new" this is the
        existing candidate's id.  For "no_match" and "conflict" this is None.
    superseded_memory_id:
        The memory_id of the memory that should be marked superseded.  Set
        only when action == "supersede_old".  None otherwise.
    conflict_memory_ids:
        List of memory_ids involved in the conflict.  Set only when
        action == "conflict".  Empty list otherwise.
    similarity_score:
        Cosine similarity between the new memory and the best candidate.
        None when action == "no_match".
    reason:
        Human-readable explanation of why this decision was made.  Used as
        the ``reason`` field in ``memory.superseded`` events.
    """

    action: str
    winning_memory_id: str | None = None
    superseded_memory_id: str | None = None
    conflict_memory_ids: list[str] = field(default_factory=list)
    similarity_score: float | None = None
    reason: str = ""


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two dense vectors.

    Args:
        a: First vector, shape (D,).
        b: Second vector, shape (D,).

    Returns:
        Cosine similarity in [-1, 1].  Returns 0.0 if either vector is the
        zero vector (undefined similarity — treated as no match).

    Notes:
        - Inputs are cast to float64 internally to avoid float32 precision
          loss in the dot product.
        - The result is clipped to [-1, 1] to guard against floating-point
          rounding that could produce values slightly outside that range.
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    raw = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(raw, -1.0, 1.0))


def chain_head(memory: Memory, store: "dict[str, Memory]") -> Memory:
    """Walk a supersession chain and return the current head.

    The chain head is the most recent (non-superseded) memory in the chain
    rooted at ``memory``.  If ``memory`` is itself not superseded, it is the
    head.

    Args:
        memory: Starting point of the chain walk.
        store: Dict mapping memory_id -> Memory.  Typically a snapshot of
               the memories retrieved from the VectorStore.  Does not need
               to be the full store — only memories reachable via
               ``superseded_by`` links need to be present.

    Returns:
        The head Memory (``superseded_by is None``).

    Raises:
        KeyError: If a ``superseded_by`` pointer references a memory_id not
                  present in ``store``.  This indicates a data integrity
                  problem in the store.
        RuntimeError: If a cycle is detected (chain length > 1000 nodes).

    Notes:
        The cycle guard (1000 nodes) is a safety net.  Legitimate chains are
        short (usually 2-5 nodes).  Cycles indicate a storage corruption that
        bypassed ``SupersessionCycleError`` validation.
    """
    visited: set[str] = set()
    current = memory
    while current.superseded_by is not None:
        if current.memory_id in visited:
            raise RuntimeError(
                f"Supersession cycle detected at memory_id={current.memory_id!r}"
            )
        visited.add(current.memory_id)
        if len(visited) > 1000:
            raise RuntimeError(
                "Supersession chain exceeds 1000 nodes — likely a cycle"
            )
        current = store[current.superseded_by]
    return current


def _lww_winner(
    new_memory: Memory,
    candidate: Memory,
    similarity: float,
    new_id_hint: str,
) -> SupersessionDecision:
    """Apply Last-Write-Wins semantics to a (new_memory, candidate) pair.

    Args:
        new_memory:  The memory being ingested.
        candidate:   The existing candidate (must be the chain head).
        similarity:  Pre-computed cosine similarity between the two.
        new_id_hint: The memory_id that the caller will assign to the new
                     memory if it wins.  Passed through into the decision.

    Returns:
        A ``SupersessionDecision`` with action "supersede_old" or "reject_new".
    """
    new_ts: datetime = new_memory.created_at
    cand_ts: datetime = candidate.created_at

    if new_ts > cand_ts:
        # New memory is strictly newer — supersede the old one.
        return SupersessionDecision(
            action=ACTION_SUPERSEDE_OLD,
            winning_memory_id=new_id_hint,
            superseded_memory_id=candidate.memory_id,
            similarity_score=similarity,
            reason=(
                f"cosine similarity {similarity:.4f} >= threshold; "
                f"new memory is newer by LWW ({new_ts.isoformat()} > "
                f"{cand_ts.isoformat()})"
            ),
        )
    elif cand_ts > new_ts:
        # Existing memory is strictly newer — reject the new one.
        return SupersessionDecision(
            action=ACTION_REJECT_NEW,
            winning_memory_id=candidate.memory_id,
            similarity_score=similarity,
            reason=(
                f"cosine similarity {similarity:.4f} >= threshold; "
                f"existing memory is newer by LWW ({cand_ts.isoformat()} > "
                f"{new_ts.isoformat()})"
            ),
        )
    else:
        # Equal timestamps — break tie by importance.
        if new_memory.importance > candidate.importance:
            return SupersessionDecision(
                action=ACTION_SUPERSEDE_OLD,
                winning_memory_id=new_id_hint,
                superseded_memory_id=candidate.memory_id,
                similarity_score=similarity,
                reason=(
                    f"cosine similarity {similarity:.4f} >= threshold; "
                    f"equal timestamps — new memory wins by higher importance "
                    f"({new_memory.importance} > {candidate.importance})"
                ),
            )
        elif candidate.importance > new_memory.importance:
            return SupersessionDecision(
                action=ACTION_REJECT_NEW,
                winning_memory_id=candidate.memory_id,
                similarity_score=similarity,
                reason=(
                    f"cosine similarity {similarity:.4f} >= threshold; "
                    f"equal timestamps — existing memory wins by higher "
                    f"importance ({candidate.importance} > "
                    f"{new_memory.importance})"
                ),
            )
        else:
            # Equal timestamps AND equal importance — new memory wins
            # (conservative: write-behind supersession is recoverable).
            return SupersessionDecision(
                action=ACTION_SUPERSEDE_OLD,
                winning_memory_id=new_id_hint,
                superseded_memory_id=candidate.memory_id,
                similarity_score=similarity,
                reason=(
                    f"cosine similarity {similarity:.4f} >= threshold; "
                    "equal timestamps and importance — new memory wins by "
                    "default (conservative LWW)"
                ),
            )


def supersede_decide(
    candidates: list[Memory],
    new_memory: Memory,
    threshold: float = DEFAULT_THRESHOLD,
    new_memory_id: str | None = None,
    store: "dict[str, Memory] | None" = None,
) -> SupersessionDecision:
    """Decide how the new memory relates to the retrieved candidates.

    This is the top-level entry point for the supersession algorithm.  Callers
    with their own retrieval can use this function directly; ``ContextEngine``
    wraps it with VectorStore integration.

    Algorithm steps
    ---------------
    1. Discard candidates with no embedding.
    2. Compute cosine similarity between ``new_memory.embedding`` and each
       candidate's embedding.
    3. Retain candidates whose similarity >= ``threshold``.
    4. If no candidates remain: return ``no_match``.
    5. Walk each surviving candidate's supersession chain to find its head.
    6. Deduplicate by chain head (multiple candidates in the same chain reduce
       to one decision).
    7. If exactly one chain head survives: apply LWW to produce
       ``supersede_old`` or ``reject_new``.
    8. If multiple distinct chain heads survive: return ``conflict``.

    Args:
        candidates: Memories retrieved from the VectorStore for the query.
            Typically the top-K results from a semantic search.  May be empty.
        new_memory: The memory being ingested.  Must have ``embedding`` set;
            if None, raises ``ValueError``.
        threshold: Cosine similarity threshold.  Default 0.65 per ADR-001.
            Must be in (0, 1].
        new_memory_id: The memory_id that will be assigned to the new memory
            if it wins (used in decision output).  If None, a placeholder
            ``"<new>"`` is used.
        store: Dict mapping memory_id -> Memory for chain-head resolution.
            If None, chains are not walked (candidates are treated as their
            own chain heads).  Pass a populated dict when doing full chain
            inspection.

    Returns:
        ``SupersessionDecision`` describing the outcome.

    Raises:
        ValueError: If ``new_memory.embedding`` is None or if ``threshold``
            is outside (0, 1].
    """
    if new_memory.embedding is None:
        raise ValueError("new_memory.embedding must not be None")
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")

    effective_new_id: str = new_memory_id or "<new>"

    # Step 1–3: filter candidates by similarity threshold
    above_threshold: list[tuple[Memory, float]] = []
    for candidate in candidates:
        if candidate.embedding is None:
            continue
        sim = cosine_similarity(new_memory.embedding, candidate.embedding)
        if sim >= threshold:
            above_threshold.append((candidate, sim))

    # Step 4: no candidates above threshold
    if not above_threshold:
        return SupersessionDecision(
            action=ACTION_NO_MATCH,
            reason=f"No candidates with cosine similarity >= {threshold}",
        )

    # Step 5–6: resolve chain heads, deduplicate
    effective_store: dict[str, Memory] = store or {}
    # Build a local lookup of all candidates for chain walking
    candidate_lookup: dict[str, Memory] = {
        c.memory_id: c for c, _ in above_threshold
    }
    candidate_lookup.update(effective_store)

    head_map: dict[str, tuple[Memory, float]] = {}
    for candidate, sim in above_threshold:
        try:
            head = chain_head(candidate, candidate_lookup)
        except (KeyError, RuntimeError):
            # Can't resolve chain — treat candidate as its own head
            head = candidate
        # Keep highest similarity per chain head
        if head.memory_id not in head_map or sim > head_map[head.memory_id][1]:
            head_map[head.memory_id] = (head, sim)

    heads = list(head_map.values())

    # Step 8: multiple distinct chain heads — conflict
    if len(heads) > 1:
        conflict_ids = [h.memory_id for h, _ in heads]
        best_sim = max(s for _, s in heads)
        return SupersessionDecision(
            action=ACTION_CONFLICT,
            conflict_memory_ids=conflict_ids,
            similarity_score=best_sim,
            reason=(
                f"{len(heads)} memories exceed similarity threshold {threshold}; "
                "cannot determine winner deterministically — emitting conflict"
            ),
        )

    # Step 7: single chain head — apply LWW
    best_head, best_sim = heads[0]
    return _lww_winner(
        new_memory=new_memory,
        candidate=best_head,
        similarity=best_sim,
        new_id_hint=effective_new_id,
    )
