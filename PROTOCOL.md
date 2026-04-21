# Belay Protocol — Specification v0.1 (Alpha)

**Status**: Alpha (v0.1 — breaking changes expected through v1.0)  
**Date**: 2026-04-18  
**Authors**: Anchorpoint Consulting  
**Reference implementation**: `belay-context-engine` (Python, this repository)

This document is the authoritative specification for the Belay Protocol — the
set of rules that govern deterministic deduplication, supersession, conflict
detection, and canonicalization of LLM memory entries. Implementers in other
languages (Rust, TypeScript, Go) must conform to this specification. The Python
reference implementation is the ground truth.

---

## Table of Contents

1. [Design principles](#1-design-principles)
2. [Definitions](#2-definitions)
3. [Memory data model](#3-memory-data-model)
4. [Canonicalization rules](#4-canonicalization-rules)
5. [Content hashing](#5-content-hashing)
6. [Supersession algorithm](#6-supersession-algorithm)
7. [Conflict detection and resolution](#7-conflict-detection-and-resolution)
8. [Event schemas](#8-event-schemas)
9. [VectorStore interface contract](#9-vectorstore-interface-contract)
10. [Cross-language compatibility](#10-cross-language-compatibility)
11. [Versioning](#11-versioning)

---

## 1. Design principles

### 1.1 Zero-inference invariant

The Belay Protocol engine MUST NOT call any LLM provider, bundle any inference
runtime, or require any API key at the protocol layer. This is non-negotiable.

- **Conflict detection** is deterministic: cosine similarity + chain inspection + timestamp comparison.
- **Conflict resolution** is deferred to the user's LLM client via MCP tool calls.
- Any implementation that imports `anthropic`, `openai`, `google-genai`, `litellm`, `transformers`, `torch`, `tensorflow`, `mlx`, or any other LLM provider or inference runtime is non-conformant.

### 1.2 Determinism

Given identical inputs (candidates, new memory, threshold), the supersession algorithm MUST produce identical output across all conformant implementations. There are no probabilistic steps, no randomness, no sampling.

### 1.3 Preservation over deletion

Memories are never hard-deleted by the engine. Superseded memories remain in the event log. The projection marks them inactive. This enables chain inspection, audit, and Phase 3 sync replay.

### 1.4 Event sourcing

All state changes produce event payloads. The event log is append-only and authoritative. The VectorStore (projection) is a derived view that can be rebuilt from the event log.

---

## 2. Definitions

| Term | Definition |
|------|------------|
| **Memory** | A single persistent context record: content string, embedding vector, metadata, and provenance fields. |
| **Embedding** | A dense float32 vector representing the semantic content of a memory. Produced by an external model (not this library). |
| **Supersession** | The act of marking an older memory as replaced by a newer one. The older memory is preserved in the event log. |
| **Chain** | A linked sequence of memories where each is superseded by the next. The head of the chain is the current authoritative version. |
| **Chain head** | The most recent non-superseded memory in a chain. |
| **Conflict** | Two or more memories above the similarity threshold that cannot be deterministically resolved. Queued for user resolution. |
| **Threshold** | The cosine similarity value above which two memories are considered semantically close enough to trigger supersession or conflict logic. Default: 0.65. |
| **Content hash** | The SHA-256 hex digest of the canonical byte representation of a memory payload. |
| **Canonical form** | The deterministic byte representation of a JSON object, produced by applying the canonicalization rules in Section 4. |

---

## 3. Memory data model

A conformant Memory record has the following fields:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `memory_id` | string (UUID) | yes | Unique identifier. UUIDv7 recommended for time-ordered insertion. |
| `content` | string (non-empty) | yes | Text content. |
| `content_hash` | string (64 hex chars) | yes | SHA-256 of canonical form. See §5. |
| `layer` | enum | yes | One of: `domain`, `workflow`, `behavioral`, `artifact`. |
| `tags` | list[string] | yes | Free-form classification tags. May be empty list. |
| `importance` | float [0, 1] | yes | Weight for LWW tie-breaking. Default 0.5. |
| `embedding` | float32 vector | required for engine | Dense representation. Dimension is VectorStore-configured. |
| `created_at` | ISO 8601 UTC datetime | yes | Time of initial creation. |
| `updated_at` | ISO 8601 UTC datetime | yes | Time of last in-place update. Equals `created_at` if never patched. |
| `superseded_by` | string (UUID) or null | yes | ID of the superseding memory. Null if active. |
| `is_active` | bool | yes | False if soft-deleted. |
| `source` | string or null | no | Actor that created this memory (e.g. `mcp_client:claude-desktop`). |
| `metadata` | JSON object | yes | Arbitrary extra data. May be empty object. |

---

## 4. Canonicalization rules

Canonicalization produces a deterministic byte representation of a JSON-serializable value.
Used exclusively for content-addressed events (`memory.*`, `artifact.*`).
Control-plane events use ordinary JSON.

### 4.1 Rule sequence

Apply the following rules **in order**:

**Rule 1 — Null-key omission**

Recursively traverse the input object. Remove any key-value pair from any dict/object where the value is JSON `null` (Python `None`). This removal happens at every depth. After removal, empty objects `{}` are kept. Array elements that are `null` are NOT removed — null omission applies only to object keys.

Examples:
- `{"a": 1, "b": null}` → `{"a": 1}`
- `{"a": null}` → `{}`
- `{"x": {"y": null, "z": 1}}` → `{"x": {"z": 1}}`
- `[1, null, 3]` → `[1, null, 3]` (array null preserved)

**Rule 2 — Unicode NFC normalization**

Apply Unicode NFC normalization to all string values and all string keys at every depth. This means:
- `"cafe\u0301"` (NFD: e + combining acute) → `"caf\u00e9"` (NFC: precomposed é)
- Keys are normalized before sorting to ensure consistent UTF-16 code-unit ordering.
- Emoji and already-NFC strings are unchanged.

NFC normalization library requirements:
- Python: `unicodedata.normalize('NFC', s)` (stdlib)
- Rust: `unicode-normalization` crate, `nfc()` iterator
- TypeScript: `str.normalize('NFC')`
- Go: `golang.org/x/text/unicode/norm`, `norm.NFC.String(s)`

**Rule 3 — RFC 8785 JCS serialization**

After applying Rules 1 and 2, serialize the processed value using RFC 8785 JSON Canonicalization Scheme (JCS). JCS specifies:
- Object keys sorted by Unicode code-point value (UTF-16 code units; surrogate pairs resolved per RFC 8785 §3.2.3)
- No insignificant whitespace (no spaces, no newlines)
- Numbers serialized using IEEE 754 double-precision rules (same as ECMAScript `JSON.stringify`)
- Strings with proper Unicode escaping where required
- Output is UTF-8 encoded bytes

JCS library references:
- Python: `jcs` package (`pip install jcs`)
- Rust: `serde_jcs` crate
- TypeScript: `canonicalize` package (`npm install canonicalize`)
- Go: manual implementation or `github.com/cyberphone/json-canonicalization`

### 4.2 Scope

Canonicalization is applied to the entire memory payload object (all fields listed in §3) before computing the content_hash. For event envelopes, the `payload` field of content-addressed event types is canonicalized.

### 4.3 Stability guarantee

The canonical form is stable across implementations and platforms for a given logical value. The canonicalization rules constitute a protocol version; any change to the rules requires a protocol version bump and a new fixture pack.

---

## 5. Content hashing

```
content_hash(obj) = SHA-256_hex(canonicalize(obj))
```

Where `SHA-256_hex` is the lowercase hexadecimal representation of the 256-bit SHA-256 digest.

The result is a 64-character lowercase hex string.

The `sha256:` prefix MAY be prepended by consumers for storage (e.g. `sha256:abc123...`), but the primitive function returns the bare 64-char hex string.

---

## 6. Supersession algorithm

### 6.1 Inputs

| Input | Type | Description |
|-------|------|-------------|
| `candidates` | list[Memory] | Memories retrieved from VectorStore. May be empty. |
| `new_memory` | Memory | The memory being ingested. Must have `embedding` set. |
| `threshold` | float (0, 1] | Cosine similarity threshold. Default 0.65. |
| `store` | dict[str, Memory] | Optional snapshot for chain-head resolution. |

### 6.2 Algorithm

```
function supersede_decide(candidates, new_memory, threshold=0.65, store={}):
    # 1. Validate inputs
    assert new_memory.embedding is not None
    assert 0 < threshold <= 1

    # 2. Compute cosine similarity; retain above-threshold candidates
    above_threshold = []
    for candidate in candidates:
        if candidate.embedding is None: continue
        sim = cosine_similarity(new_memory.embedding, candidate.embedding)
        if sim >= threshold:
            above_threshold.append((candidate, sim))

    # 3. No matches
    if len(above_threshold) == 0:
        return Decision(action="no_match")

    # 4. Resolve chain heads
    head_map = {}  # chain_head_id -> (head_memory, best_similarity)
    for (candidate, sim) in above_threshold:
        head = chain_head(candidate, store ∪ {c.memory_id: c for c, _ in above_threshold})
        if head.memory_id not in head_map or sim > head_map[head.memory_id].sim:
            head_map[head.memory_id] = (head, sim)

    heads = list(head_map.values())

    # 5. Multiple chain heads = conflict
    if len(heads) > 1:
        return Decision(
            action="conflict",
            conflict_memory_ids=[h.memory_id for h, _ in heads],
            similarity_score=max(s for _, s in heads)
        )

    # 6. Single chain head = LWW
    (best_head, best_sim) = heads[0]
    return lww_decide(new_memory, best_head, best_sim)

function lww_decide(new_memory, candidate, similarity):
    if new_memory.created_at > candidate.created_at:
        return Decision(action="supersede_old", superseded_memory_id=candidate.memory_id, ...)
    elif candidate.created_at > new_memory.created_at:
        return Decision(action="reject_new", winning_memory_id=candidate.memory_id, ...)
    else:  # equal timestamps
        if new_memory.importance > candidate.importance:
            return Decision(action="supersede_old", ...)
        elif candidate.importance > new_memory.importance:
            return Decision(action="reject_new", ...)
        else:
            # Conservative: new memory wins on all-equal
            return Decision(action="supersede_old", ...)
```

### 6.3 Cosine similarity

```
cosine_similarity(a, b):
    norm_a = ||a||_2
    norm_b = ||b||_2
    if norm_a == 0 or norm_b == 0: return 0.0
    raw = dot(a, b) / (norm_a * norm_b)
    return clip(raw, -1.0, 1.0)
```

Computation MUST be performed in float64 (even if inputs are float32) to minimize precision loss.

### 6.4 Chain head resolution

```
chain_head(memory, store):
    visited = {}
    current = memory
    while current.superseded_by is not None:
        if current.memory_id in visited:
            raise CycleError
        visited.add(current.memory_id)
        if len(visited) > 1000:
            raise CycleError  # safety net
        current = store[current.superseded_by]  # raises KeyError if missing
    return current
```

### 6.5 Decision actions

| Action | Meaning | Engine behavior |
|--------|---------|-----------------|
| `no_match` | No candidate above threshold | Insert new memory as fresh record |
| `supersede_old` | New memory supersedes best candidate | Mark candidate `superseded_by = new_memory_id`; insert new memory |
| `reject_new` | Candidate is more authoritative | Discard new memory; no events emitted |
| `conflict` | Multiple candidates above threshold; cannot decide | Insert new memory; emit `conflict.detected`; enqueue for user resolution |

---

## 7. Conflict detection and resolution

### 7.1 Detection

Conflict detection is a pure read-ahead operation. It performs the same retrieval and threshold comparison as `ingest()` but does NOT write to the store.

A conflict is detected when `supersede_decide()` returns `action="conflict"`.

### 7.2 Resolution (zero-inference)

The engine NEVER calls a model to resolve conflicts. It emits a `conflict.detected` event and stops. The resolution flow is:

1. Engine emits `conflict.detected` with the conflicting memory IDs.
2. Consumer (Belay MCP server) enqueues the conflict in a pending-conflict store.
3. User's LLM client calls `list_pending_conflicts` MCP tool → sees the conflict.
4. User's LLM client presents the conflict to the user, gathers a decision.
5. User's LLM client calls `resolve_conflict(conflict_id, decision, ...)` MCP tool.
6. Consumer writes a `conflict.resolved` event and applies the resolution to the VectorStore.

This flow requires no API key on the Belay side. The user's existing LLM subscription handles the adjudication.

### 7.3 Resolution actions

| Resolution | Engine action |
|------------|---------------|
| `keep_old` | New memory discarded; old memory remains active |
| `keep_new` | Old memory superseded by new; `resolve_supersession(old, new)` |
| `supersede` | Same as `keep_new` but with explicit caller intent |
| `merge` | Caller provides `resulting_memory_id`; both originals superseded by merged memory |
| `dismiss` | No state change; both memories remain active |

---

## 8. Event schemas

All timestamps are ISO 8601 UTC (e.g. `2026-04-18T12:00:00.000Z`).

### 8.1 `memory.created`

```json
{
  "memory_id": "string (UUID)",
  "content": "string (non-empty)",
  "content_hash": "string (64 hex chars)",
  "layer": "domain|workflow|behavioral|artifact",
  "tags": ["string", "..."],
  "importance": 0.5,
  "created_at": "ISO 8601 UTC",
  "source": "string or null"
}
```

### 8.2 `memory.updated`

```json
{
  "memory_id": "string (UUID)",
  "patch": { "field": "new_value" },
  "updated_at": "ISO 8601 UTC"
}
```

Prefer `memory.superseded` for content changes. Use `memory.updated` only for cosmetic patches (tag corrections, importance re-weighting).

### 8.3 `memory.superseded`

```json
{
  "old_memory_id": "string (UUID)",
  "new_memory_id": "string (UUID)",
  "reason": "string or null",
  "superseded_at": "ISO 8601 UTC",
  "similarity_score": 0.82
}
```

### 8.4 `conflict.detected`

```json
{
  "conflict_id": "string (UUID)",
  "memory_id_a": "string (UUID)",
  "memory_id_b": "string (UUID)",
  "similarity_score": 0.78,
  "detected_at": "ISO 8601 UTC",
  "context": "string or null"
}
```

### 8.5 `conflict.resolved`

```json
{
  "conflict_id": "string (UUID)",
  "resolution": "keep_old|keep_new|supersede|merge|dismiss",
  "resolved_at": "ISO 8601 UTC",
  "resolved_by": "string or null",
  "notes": "string or null",
  "resulting_memory_id": "string (UUID) or null"
}
```

`resulting_memory_id` MUST be set when `resolution = "merge"`. It is `null` for all other resolution types.

---

## 9. VectorStore interface contract

### 9.1 Required methods

**`search(query_embedding, k, filter=None) -> list[Memory]`**

- Returns the `k` most similar active, non-superseded memories ordered by cosine similarity descending.
- `filter["include_superseded"]=True` includes superseded memories in results.
- `filter["layer"]` restricts to specific layers.
- `filter["min_importance"]` excludes memories below the threshold.
- Unknown filter keys MUST be ignored (forward compatibility).
- Raises `EmbeddingDimensionMismatchError` on wrong-dimension query.

**`upsert(memory) -> None`**

- If `memory_id` not found: insert.
- If `memory_id` found with same `content_hash`: no-op.
- If `memory_id` found with different `content_hash`: update in-place.
- Raises `VectorStoreDuplicateError` if a different `memory_id` holds the same `content_hash`.

**`delete(memory_id) -> None`**

- Soft-deletes the memory (sets `is_active=False`).
- Raises `VectorStoreNotFoundError` if not found.
- Does NOT remove the record; the event log is authoritative.

**`get(memory_id) -> Memory`**

- Returns the memory regardless of active/superseded status.
- Raises `VectorStoreNotFoundError` if not found.

### 9.2 Exception contract

All exceptions from VectorStore methods MUST be subclasses of `VectorStoreError`.
Backend-specific exceptions (sqlite3, psycopg, etc.) MUST be wrapped.

### 9.3 Invariants

1. Embedding dimension is consistent within a store instance. The first `upsert()` establishes the dimension.
2. `search()` returns active memories only by default. Active = not soft-deleted. Superseded-but-active memories are excluded unless `include_superseded=True`.
3. `get()` returns any memory regardless of status.

---

## 10. Cross-language compatibility

### 10.1 Fixture pack

The `fixtures/canonicalization/` directory contains reference test vectors for the canonicalization algorithm. All conformant implementations must pass all fixtures.

Fixture structure:
```
fixtures/canonicalization/
    NNN-description/
        input.json        -- Input value
        canonical.bytes   -- Expected canonical bytes (exact binary)
        sha256.txt        -- Expected SHA-256 hex digest (64 chars)
        description.md    -- One-line description
```

### 10.2 Validation procedure

For each fixture `NNN-*`:
1. Parse `input.json` as a JSON value.
2. Apply canonicalization (§4).
3. Assert: `produced_bytes == canonical.bytes` (exact binary equality).
4. Assert: `SHA-256(produced_bytes) == sha256.txt`.

All 46 fixtures must pass before an implementation is considered protocol-conformant.

### 10.3 Known compatibility notes

- **-0.0 (negative zero)**: Per IEEE 754 and RFC 8785, `-0` and `0` are both serialized as `0`. Implementations should not produce `-0` in output.
- **NaN and Infinity**: Not valid JSON. Inputs containing these values are undefined behavior; implementations MAY raise or substitute.
- **Large integers**: JSON number serialization follows IEEE 754 double-precision. Integers > 2^53 may lose precision. This is a protocol boundary; callers should use strings for large integers that require exact representation.
- **Non-BMP Unicode**: Characters in the supplementary planes (U+10000+) must be handled correctly by the JCS sort (UTF-16 surrogate pair ordering per RFC 8785 §3.2.3).

---

## 11. Versioning

This document is Belay Protocol v0.1 (alpha).

**Versioning rules:**
- A canonicalization rule change is a MAJOR version bump.
- A new event type is a MINOR version bump.
- A new optional VectorStore filter key is a PATCH version bump.
- The fixture pack must be updated for any MAJOR or MINOR bump.

**Backward compatibility:**
- Implementations MUST ignore unknown event fields (forward compatibility).
- Implementations MUST ignore unknown VectorStore filter keys.
- A v1.x implementation MUST accept events produced by any v1.y implementation.
