# Changelog

All notable changes to `belay-context-engine` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.1] - 2026-04-18

### Security

- **C-1 (CRITICAL):** Removed internal system and client names from all
  OSS-bound files. Three locations patched: `events.py` docstring,
  `backends/pgvector.py` module docstring, `CHANGELOG.md` architecture note.
  All replaced with generic/neutral phrasing. Final name-leakage grep: zero
  hits across `src/`, `CHANGELOG.md`, `README.md`, `PROTOCOL.md`,
  `pyproject.toml`.
- **C-2 (CRITICAL):** Removed unused `import pickle` from
  `backends/sqlite_vec.py:53`. Pickle was imported but never used; its
  presence in an OSS library is a security signal (RCE deserialization risk).
  No other pickle usage exists in `src/`.
- **H-1 (HIGH):** Added `max_length` constraints to all 16 unbounded string
  fields across the 5 Pydantic `BaseModel` event payload classes in
  `events.py`. Fields and chosen limits: `memory_id` (128), `content` (65536),
  `content_hash` (128), `source` (1024), `old_memory_id` (128),
  `new_memory_id` (128), `reason` (1024), `conflict_id` (128),
  `memory_id_a` (128), `memory_id_b` (128), `context` (1024),
  `resolved_by` (1024), `notes` (65536), `resulting_memory_id` (128), and
  `memory_id` in `MemoryUpdatedPayload` (128).

### Fixed

- **R1:** Resolved all 4 `mypy --strict` errors in `src/`:
  - `engine.py`: Added `assert memory.embedding is not None` after the
    dataclass reassignment block to re-establish the non-None invariant for
    the type checker. Removes the false-positive `arg-type` error at the
    `search()` call site without using `# type: ignore`.
  - `engine.py`: Removed two stale `# type: ignore[misc]` comments on
    dataclass mutation lines (Memory is not a frozen dataclass; the ignores
    were never needed and triggered `unused-ignore` errors).
  - `canonicalize.py`: Wrapped `jcs.canonicalize()` return value in
    `cast(bytes, ...)` to satisfy the declared `-> bytes` return type. The
    `jcs` package lacks a typed stub; `cast` is the correct fix.
  - `mypy --strict` now reports: `Success: no issues found in 11 source files`.
- **R3:** Corrected fixture count in CHANGELOG. Was 35; actual count is 46
  (verified via `ls fixtures/canonicalization/ | wc -l`).

### Changed

- **R2 (Path A):** Actual measured coverage is 90% (502 statements, 48
  missing) with `backends/pgvector.py` omitted per `pyproject.toml` coverage
  config (Postgres not available in test environment). Coverage measured with
  `pytest --cov=belay_context_engine --cov-config=pyproject.toml`. Previous
  CHANGELOG entry claimed 90%; that claim is now accurate.

---

## [0.1.0] - 2026-04-18

### Added

- `ContextEngine` — wrapped supersession engine with pluggable `VectorStore`.
  Methods: `ingest()`, `detect_conflict()`, `resolve_supersession()`, `read_head()`.
- `supersede_decide()` — pure-function supersession decision logic (ADR-001
  deterministic core). Callers with their own retrieval pipeline can use this
  without the wrapped engine.
- `cosine_similarity()` — float64-stable cosine similarity for embedding pairs.
- `chain_head()` — supersession chain walker.
- `VectorStore` ABC — pluggable storage interface with documented invariants.
- `SQLiteVecStore` — SQLite + sqlite-vec reference backend (`[sqlite-vec]` extra).
- `PgvectorStore` — PostgreSQL + pgvector reference backend (`[pgvector]` extra).
- `canonicalize()` — RFC 8785 JCS + Unicode NFC + null-key omission.
- `content_hash()` — SHA-256 of canonical form.
- Event schema Pydantic v2 models: `MemoryCreatedPayload`, `MemoryUpdatedPayload`,
  `MemorySupersededPayload`, `ConflictDetectedPayload`, `ConflictResolvedPayload`.
- Custom exception hierarchy: `BelayContextEngineError` and subtypes.
- 46 cross-language canonicalization fixtures at `fixtures/canonicalization/`.
- Full test suite: algorithm, canonicalize, hashing, events, sqlite-vec backend,
  pgvector backend, engine integration, fixture validation, zero-LLM-deps gate.
- `PROTOCOL.md` — standalone protocol specification for cross-language implementers.
- Zero-inference invariant enforced at the dependency level (no LLM provider deps
  in `pyproject.toml`; enforced by `test_zero_llm_deps.py`).

### Architecture notes

- Derived from a production memory system's ADR-001 supersession engine (in
  production since February 2026).
- LLM-adjudication step intentionally removed. Conflict detection is
  deterministic; resolution is deferred to the user's LLM client via MCP tools.
- Python ≥ 3.11 required. Pydantic v2 for event schemas. numpy for vector math.
  jcs for RFC 8785 canonicalization.
