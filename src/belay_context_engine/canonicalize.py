"""
Belay canonicalization: RFC 8785 JCS + Unicode NFC + null-key omission.

Protocol specification
----------------------
Belay canonicalization is used exclusively for content-addressed events
(memory.*, artifact.*).  Control-plane events use ordinary JSON.

The canonical form of an object is produced by applying three rules in order:

1. **Null-key omission**: recursively remove any key whose value is ``None``
   (JSON null) from objects at every depth.  Empty objects and arrays produced
   by this removal are kept — only the null-valued keys themselves are stripped.

2. **Unicode NFC normalisation**: every string value (not keys) is normalised
   to Unicode NFC before serialisation.  Keys are also NFC-normalised because
   JCS sort order is byte-order on UTF-8; inconsistent key normalisation would
   produce different sort orders across implementations.

3. **RFC 8785 JCS serialisation**: the pre-processed object is serialised with
   the ``jcs`` library, which produces deterministic UTF-8 bytes with:
   - keys sorted lexicographically by Unicode code-point (UTF-16 surrogate
     pairs resolved per RFC 8785 §3.2.3)
   - no insignificant whitespace
   - numbers serialised with IEEE 754 double-precision rules

Cross-language portability
--------------------------
Other-language implementations must apply the same three rules in the same
order.  The fixture pack at ``fixtures/canonicalization/`` provides reference
input/output pairs that any conforming implementation must pass.

Usage
-----
>>> from belay_context_engine.canonicalize import canonicalize
>>> canonicalize({"b": 1, "a": None, "c": "café"})
b'{"b":1,"c":"caf\\u00e9"}'   # 'a' omitted (null), 'c' NFC-normalised, keys sorted
"""

from __future__ import annotations

import unicodedata
from typing import Any, cast

import jcs

from .errors import CanonicalizationError

# Public API
__all__ = ["canonicalize", "normalize_str"]


def normalize_str(s: str) -> str:
    """Apply Unicode NFC normalisation to a string.

    NFC is the standard composed form: combining characters are merged with
    their base characters wherever a precomposed codepoint exists.

    Args:
        s: Input string (any normalisation form).

    Returns:
        NFC-normalised string.
    """
    return unicodedata.normalize("NFC", s)


def _omit_nulls(obj: Any) -> Any:
    """Recursively remove null-valued keys from objects.

    - Dict keys whose value is ``None`` are stripped at every depth.
    - List elements that are ``None`` are *kept* — null omission only applies
      to object keys, not array positions.  This preserves positional semantics
      in arrays.
    - Non-container values are returned as-is.
    """
    if isinstance(obj, dict):
        return {
            _normalize_key(k): _omit_nulls(v)
            for k, v in obj.items()
            if v is not None
        }
    if isinstance(obj, list):
        return [_omit_nulls(item) for item in obj]
    if isinstance(obj, str):
        return normalize_str(obj)
    return obj


def _normalize_key(key: str) -> str:
    """NFC-normalise a dict key.

    Keys are normalised so that JCS byte-order sorting is consistent across
    implementations regardless of the normalisation form used at construction
    time.
    """
    return normalize_str(key)


def canonicalize(obj: Any) -> bytes:
    """Produce the canonical byte representation of ``obj``.

    Applies (in order):
    1. Null-key omission — dict entries whose value is ``None`` are stripped.
    2. Unicode NFC normalisation — string values and keys are NFC-normalised.
    3. RFC 8785 JCS serialisation — deterministic UTF-8 bytes.

    Args:
        obj: Any JSON-serialisable Python value (dict, list, str, int, float,
             bool, None).  Non-JSON types raise ``CanonicalizationError``.

    Returns:
        Canonical UTF-8 bytes.

    Raises:
        CanonicalizationError: If ``obj`` contains a type that cannot be
            serialised to JSON (e.g. ``datetime``, ``set``, custom objects).

    Examples:
        >>> canonicalize({"b": 2, "a": 1})
        b'{"a":1,"b":2}'

        >>> canonicalize({"x": None, "y": "hello"})
        b'{"y":"hello"}'

        >>> canonicalize({"s": "caf\\u0065\\u0301"})  # NFD e + combining acute
        b'{"s":"caf\\u00e9"}'                           # NFC é
    """
    try:
        preprocessed = _omit_nulls(obj)
        return cast(bytes, jcs.canonicalize(preprocessed))
    except (TypeError, ValueError) as exc:
        raise CanonicalizationError(
            f"Cannot canonicalize object of type {type(obj).__name__!r}: {exc}"
        ) from exc
