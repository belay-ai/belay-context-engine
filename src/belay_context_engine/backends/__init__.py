"""
VectorStore backend implementations for belay-context-engine.

Available backends
------------------
- ``sqlite_vec``: SQLite + sqlite-vec.  No external service required.
  Install extra: ``pip install 'belay-context-engine[sqlite-vec]'``

- ``pgvector``: PostgreSQL + pgvector.  Requires a running Postgres instance.
  Install extra: ``pip install 'belay-context-engine[pgvector]'``

Both backends implement the ``VectorStore`` ABC defined in
``belay_context_engine.vectorstore``.
"""
