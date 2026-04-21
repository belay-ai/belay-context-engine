"""
Content hashing for Belay events and memories.

The content hash is a SHA-256 digest of the canonical byte representation of
an object.  It is used as:
- A deduplication key: two memories with the same content_hash have identical
  logical content regardless of key ordering or Unicode normalisation form.
- An integrity sentinel: stored alongside events so ``verify_integrity`` can
  detect corruption without re-reading the full payload.
- A content-addressed artifact key: artifacts are deduplicated by hash at
  storage time (Phase 1 Phase 3 portability).

Hash format
-----------
The returned string is a 64-character lowercase hexadecimal SHA-256 digest,
*without* a ``sha256:`` prefix.  Callers who need the prefixed form (e.g. for
embedding in an event envelope's ``content_hash`` field) should prepend it:

    prefixed = "sha256:" + content_hash(obj)

This keeps the primitive clean and the prefixing explicit.

Stability guarantee
-------------------
The hash is stable across Python versions and platforms for a given
``obj`` value, because it is derived from the deterministic canonical bytes
produced by ``canonicalize()``.  The only way a hash changes is if the
canonicalization rules change — which constitutes a Belay Protocol version
bump and requires a new fixture pack.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .canonicalize import canonicalize

__all__ = ["content_hash"]


def content_hash(obj: Any) -> str:
    """Compute the SHA-256 hex digest of the canonical form of ``obj``.

    Args:
        obj: Any JSON-serialisable Python value.

    Returns:
        64-character lowercase hexadecimal string.

    Raises:
        CanonicalizationError: If ``obj`` cannot be serialised to canonical
            bytes (propagated from ``canonicalize()``).

    Examples:
        >>> content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})
        True   # key order does not affect the hash

        >>> content_hash({"x": None, "y": "hi"}) == content_hash({"y": "hi"})
        True   # null-valued keys are stripped before hashing

        >>> len(content_hash({}))
        64
    """
    raw: bytes = canonicalize(obj)
    return hashlib.sha256(raw).hexdigest()
