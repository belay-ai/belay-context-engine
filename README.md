# belay-context-engine

**Belay Context Engine** — deterministic deduplication and supersession for LLM memory.
MIT licensed. Python reference implementation of the Belay Protocol.

```
pip install belay-context-engine
```

---

## What it does

`belay-context-engine` is the deterministic core of the Belay Protocol. It handles:

- **Deduplication**: detecting when a new memory is semantically equivalent to an existing one
- **Supersession**: when a newer memory replaces an older one, the old one is marked superseded (not deleted) — the chain is preserved
- **Conflict detection**: when two memories are similar but neither can deterministically win (same timestamp, same importance), a `conflict.detected` event is emitted for the user's LLM client to resolve
- **Event emission**: every state change produces typed event payloads; consumers write them to their event log

## What it does NOT do

- **No LLM calls** — zero inference, zero API keys. This is a hard architectural invariant enforced at the `pyproject.toml` level and verified by the test suite.
- **No storage commitment** — the `VectorStore` interface is pluggable. You bring your own backend (SQLite + sqlite-vec, pgvector, or your own).
- **No sync** — multi-instance synchronization is a Phase 3 Belay product feature built on top of this library.
- **No embeddings** — you provide the embedding vectors. This library is embedding-model-agnostic.

---

## Architecture overview

```
Your embedding model           Your LLM client (Claude Desktop, ChatGPT, etc.)
       |                                      |
       v                                      v
[embedding: np.ndarray]          [MCP tools: resolve_conflict, etc.]
       |                                      |
       +----> ContextEngine <----------------+
                   |
                   | uses
                   v
            VectorStore (pluggable)
            - SQLiteVecStore (Phase 1 default)
            - PgvectorStore (Phase 3 / home-brain)
            - your own implementation

ContextEngine outputs:
   ingest()               -> [MemoryCreatedPayload, MemorySupersededPayload?, ConflictDetectedPayload?]
   detect_conflict()      -> ConflictDetectedPayload | None
   resolve_supersession() -> [MemorySupersededPayload]
   read_head()            -> Memory
```

The consumer (Belay Phase 1 binary, or your own application) is responsible for:
1. Computing embeddings (call your embedding model before `ingest()`)
2. Writing emitted event payloads to an event log
3. Draining the conflict queue (via MCP tools exposed to the user's LLM client)
4. Routing `conflict.resolved` write-backs into `resolve_supersession()`

---

## Installation

**Core (no backend):**
```bash
pip install belay-context-engine
```

**With SQLite + sqlite-vec (Phase 1 / single-binary use):**
```bash
pip install 'belay-context-engine[sqlite-vec]'
```

**With pgvector (Phase 3 / home-brain use):**
```bash
pip install 'belay-context-engine[pgvector]'
```

**Development:**
```bash
pip install 'belay-context-engine[sqlite-vec,pgvector,dev]'
```

Python ≥ 3.11 required.

---

## Usage

### Wrapped engine (recommended)

```python
from belay_context_engine import ContextEngine, Memory
from belay_context_engine.backends.sqlite_vec import SQLiteVecStore
import numpy as np

# Set up storage (in-memory for this example)
store = SQLiteVecStore.create_in_memory(embedding_dim=384)
engine = ContextEngine(store=store, threshold=0.65)

# Ingest a memory (you provide the embedding)
mem = Memory(
    memory_id="01J9...",            # UUIDv7 recommended
    content="Prefer Python over Node for backend services.",
    content_hash=content_hash({"content": "Prefer Python over Node..."}),
    layer="workflow",
    embedding=np.array([...], dtype=np.float32),  # 384-dim from your model
    importance=0.7,
)
events = engine.ingest(mem)

for event in events:
    print(type(event).__name__, event.model_dump())
    # write to your event log here
```

### Pure algorithm (no storage)

For callers with their own retrieval pipeline:

```python
from belay_context_engine.algorithm import supersede_decide
from belay_context_engine.vectorstore import Memory
import numpy as np

# Your own retrieval produces candidates
candidates: list[Memory] = my_vector_store.search(query_vec, k=10)

new_mem = Memory(
    memory_id="new_id",
    content="...",
    embedding=query_vec,
    ...
)

decision = supersede_decide(candidates=candidates, new_memory=new_mem)
print(decision.action)          # "no_match" | "supersede_old" | "reject_new" | "conflict"
print(decision.superseded_memory_id)
print(decision.reason)
```

### Custom VectorStore

```python
from belay_context_engine.vectorstore import VectorStore, Memory
import numpy as np

class MyStore(VectorStore):
    def search(self, query_embedding, k, filter=None):
        ...  # return list[Memory] ordered by cosine similarity desc

    def upsert(self, memory):
        ...  # insert or update

    def delete(self, memory_id):
        ...  # soft-delete; raise VectorStoreNotFoundError if not found

    def get(self, memory_id):
        ...  # return Memory; raise VectorStoreNotFoundError if not found
```

### Content hashing

```python
from belay_context_engine import canonicalize, content_hash

# Canonical bytes (RFC 8785 JCS + NFC + null-omission)
b = canonicalize({"content": "hello", "layer": "domain"})
# b'{"content":"hello","layer":"domain"}'

# SHA-256 hex digest
h = content_hash({"content": "hello", "layer": None, "layer2": "domain"})
# null-valued keys omitted before hashing
```

---

## Protocol specification

The full protocol specification is in [PROTOCOL.md](./PROTOCOL.md). This section is a summary.

### Canonicalization rules

Applied in order:
1. **Null-key omission**: recursively remove any dict key whose value is `null`/`None`. Array `null` elements are kept.
2. **Unicode NFC normalization**: all string values and keys are NFC-normalized. Keys are normalized before sorting to ensure consistent byte-order.
3. **RFC 8785 JCS**: deterministic UTF-8 serialization (keys lexicographically sorted by UTF-16 code-unit, no insignificant whitespace, IEEE 754 double-precision number format).

Canonicalization is used only for content-addressed events (`memory.*`, `artifact.*`). Control-plane events use ordinary JSON.

**Cross-language implementations** must produce identical bytes for identical inputs. The fixture pack at `fixtures/canonicalization/` is the compatibility test. 46 fixtures covering scalars, nested objects, arrays, Unicode edge cases, number edge cases, null-key omission, and key ordering.

### Supersession algorithm

ADR-001 deterministic core:

1. Retrieve top-K candidates from VectorStore via cosine similarity search.
2. Filter candidates with cosine similarity >= threshold (default 0.65).
3. Walk each candidate's supersession chain to find the chain head (most recent non-superseded version).
4. Deduplicate by chain head.
5. If zero candidates above threshold: action = `no_match` (fresh memory).
6. If exactly one chain head: apply LWW (Last-Write-Wins):
   - If new memory `created_at` > candidate `created_at`: action = `supersede_old`.
   - If candidate `created_at` > new memory `created_at`: action = `reject_new`.
   - If equal timestamps: compare `importance`. Higher wins. If also equal: new memory wins (conservative).
7. If multiple distinct chain heads above threshold: action = `conflict`. Emit `conflict.detected`. No LLM call. Defer to user's LLM client via MCP.

**Threshold**: 0.65 (same as ADR-001 / Belay Phase 1 Blueprint §7.4). Configurable.

**LWW semantics**: timestamp-primary, importance-secondary, new-wins on full tie (conservative — supersession is recoverable).

### Event schemas

All events use Pydantic v2 models. Call `.model_dump()` to serialize.

**`memory.created`** — new memory ingested:
```json
{
  "memory_id": "01J9...",
  "content": "string",
  "content_hash": "sha256hex64chars",
  "layer": "domain|workflow|behavioral|artifact",
  "tags": ["list", "of", "strings"],
  "importance": 0.5,
  "created_at": "2026-04-18T12:00:00.000Z",
  "source": "mcp_client:claude-desktop"
}
```

**`memory.updated`** — cosmetic in-place patch (prefer supersession for content changes):
```json
{
  "memory_id": "01J9...",
  "patch": {"importance": 0.8},
  "updated_at": "2026-04-18T12:00:00.000Z"
}
```

**`memory.superseded`** — old memory replaced by new; both retained in event log:
```json
{
  "old_memory_id": "01J9...A",
  "new_memory_id": "01J9...B",
  "reason": "cosine similarity 0.82 >= threshold; new memory is newer by LWW",
  "superseded_at": "2026-04-18T12:00:00.000Z",
  "similarity_score": 0.82
}
```

**`conflict.detected`** — two memories above threshold, cannot resolve deterministically:
```json
{
  "conflict_id": "01J9...",
  "memory_id_a": "01J9...A",
  "memory_id_b": "01J9...B",
  "similarity_score": 0.78,
  "detected_at": "2026-04-18T12:00:00.000Z",
  "context": "auto-detected during ingest of 01J9...C"
}
```

**`conflict.resolved`** — user's LLM client wrote a resolution back:
```json
{
  "conflict_id": "01J9...",
  "resolution": "keep_old|keep_new|supersede|merge|dismiss",
  "resolved_at": "2026-04-18T12:00:00.000Z",
  "resolved_by": "mcp_client:claude-desktop",
  "notes": "User chose the newer memory.",
  "resulting_memory_id": null
}
```

Resolution values:
- `keep_old`: the older memory is authoritative; the newer is discarded.
- `keep_new`: the newer memory is authoritative; the older is superseded.
- `supersede`: new explicitly supersedes old (engine calls `resolve_supersession()`).
- `merge`: caller produced a merged memory; `resulting_memory_id` required.
- `dismiss`: not actually a conflict; both memories are valid.

### VectorStore interface contract

See `src/belay_context_engine/vectorstore.py` for the full documented ABC.

Required methods:
- `search(query_embedding, k, filter=None) -> list[Memory]` — cosine-nearest-first, active memories only (unless `filter["include_superseded"]` is True)
- `upsert(memory) -> None` — idempotent on (memory_id, content_hash); update on different content_hash
- `delete(memory_id) -> None` — soft-delete; raise `VectorStoreNotFoundError` if not found
- `get(memory_id) -> Memory` — returns any memory regardless of active/superseded status; raise `VectorStoreNotFoundError` if not found

All exceptions must be `VectorStoreError` subclasses. Backend-specific exceptions must be wrapped.

---

## Canonicalization fixture pack

The `fixtures/canonicalization/` directory contains 46 reference fixtures. Each fixture has:
- `input.json` — the input object
- `canonical.bytes` — expected canonical byte output
- `sha256.txt` — expected SHA-256 hex digest
- `description.md` — one-line description

**Validating a new implementation:**
1. For each fixture, apply your canonicalization to `input.json`
2. Assert produced bytes == `canonical.bytes` (exact binary match)
3. Assert SHA-256(produced bytes) == `sha256.txt`

All 46 fixtures must pass before a new implementation is considered protocol-conformant.

Run the Python reference validation with:
```bash
pytest tests/test_canonicalization_fixtures.py -v
```

---

## Compatibility

| Python | Status |
|--------|--------|
| 3.11   | Tested |
| 3.12   | Tested |
| 3.13   | Tested |

| Backend     | Extra         | Service required |
|-------------|---------------|-----------------|
| sqlite-vec  | `[sqlite-vec]` | None (file or in-memory) |
| pgvector    | `[pgvector]`   | PostgreSQL ≥ 14 with `vector` extension |

---

## License

MIT. Copyright 2026 Anchorpoint Consulting. See [LICENSE](./LICENSE).
