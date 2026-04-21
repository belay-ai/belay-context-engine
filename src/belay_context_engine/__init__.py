"""
belay-context-engine — deterministic deduplication and supersession for
LLM memory.

MIT licensed.  Python reference implementation of the Belay Protocol.

Zero-inference guarantee
------------------------
This library contains no LLM provider dependencies.  It never calls a model
and holds no API keys.  All model work is the responsibility of the caller
(the Belay MCP server, which delegates to the user's LLM client).

Quick start
-----------
Wrapped engine (SQLite + sqlite-vec):

    from belay_context_engine import ContextEngine, Memory
    from belay_context_engine.backends.sqlite_vec import SQLiteVecStore
    import numpy as np

    store = SQLiteVecStore.create_in_memory(embedding_dim=384)
    engine = ContextEngine(store=store)

    mem = Memory(
        content="Prefer Python over Node for backend services.",
        layer="workflow",
        embedding=np.random.randn(384).astype(np.float32),
    )
    events = engine.ingest(mem)

Pure algorithm (no storage):

    from belay_context_engine.algorithm import supersede_decide
    # Feed your own candidates and embeddings directly.

Public API
----------
The following names are the stable public API of this package.  Everything
else is internal and may change between minor versions.
"""

from .algorithm import (
    DEFAULT_THRESHOLD,
    SupersessionDecision,
    chain_head,
    cosine_similarity,
    supersede_decide,
)
from .canonicalize import canonicalize, normalize_str
from .engine import ContextEngine
from .errors import (
    AlreadySupersededError,
    BelayContextEngineError,
    CanonicalizationError,
    EmbeddingDimensionMismatchError,
    EngineError,
    SupersessionCycleError,
    SupersessionError,
    VectorStoreConnectionError,
    VectorStoreDuplicateError,
    VectorStoreError,
    VectorStoreNotFoundError,
    VectorStoreSchemaError,
)
from .events import (
    ConflictDetectedPayload,
    ConflictResolution,
    ConflictResolvedPayload,
    MemoryCreatedPayload,
    MemoryLayer,
    MemorySupersededPayload,
    MemoryUpdatedPayload,
)
from .hashing import content_hash
from .vectorstore import Memory, VectorStore

__version__ = "0.1.1"
__all__ = [
    # Core
    "ContextEngine",
    "Memory",
    "VectorStore",
    # Algorithm
    "supersede_decide",
    "SupersessionDecision",
    "cosine_similarity",
    "chain_head",
    "DEFAULT_THRESHOLD",
    # Canonicalization + hashing
    "canonicalize",
    "normalize_str",
    "content_hash",
    # Event schemas
    "MemoryLayer",
    "ConflictResolution",
    "MemoryCreatedPayload",
    "MemoryUpdatedPayload",
    "MemorySupersededPayload",
    "ConflictDetectedPayload",
    "ConflictResolvedPayload",
    # Errors
    "BelayContextEngineError",
    "CanonicalizationError",
    "VectorStoreError",
    "VectorStoreNotFoundError",
    "VectorStoreDuplicateError",
    "VectorStoreConnectionError",
    "VectorStoreSchemaError",
    "SupersessionError",
    "SupersessionCycleError",
    "AlreadySupersededError",
    "EngineError",
    "EmbeddingDimensionMismatchError",
]
