"""
Unit tests for belay_context_engine.hashing.

Tests cover:
- Determinism: same input -> same hash, every time
- Sensitivity: different input -> different hash
- Key-order independence: {"a":1,"b":2} == {"b":2,"a":1}
- Null-key independence: {"x":None,"y":"hi"} == {"y":"hi"}
- Hash format: 64-char lowercase hex
- Empty containers
- Basic types (string, int, bool, null, array)
"""

from __future__ import annotations

import hashlib

import pytest

from belay_context_engine.hashing import content_hash
from belay_context_engine.canonicalize import canonicalize


class TestHashFormat:
    def test_returns_64_char_hex(self) -> None:
        h = content_hash({"key": "value"})
        assert len(h) == 64
        assert h == h.lower()
        int(h, 16)  # will raise ValueError if not valid hex

    def test_empty_object_hash_length(self) -> None:
        h = content_hash({})
        assert len(h) == 64

    def test_empty_array_hash_length(self) -> None:
        h = content_hash([])
        assert len(h) == 64


class TestHashDeterminism:
    def test_same_input_same_hash(self) -> None:
        obj = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
        assert content_hash(obj) == content_hash(obj)

    def test_repeated_calls_stable(self) -> None:
        obj = {"x": "hello world"}
        hashes = {content_hash(obj) for _ in range(10)}
        assert len(hashes) == 1

    def test_matches_sha256_of_canonical_bytes(self) -> None:
        obj = {"b": 2, "a": 1}
        expected = hashlib.sha256(canonicalize(obj)).hexdigest()
        assert content_hash(obj) == expected


class TestHashSensitivity:
    def test_different_values_different_hash(self) -> None:
        assert content_hash({"a": 1}) != content_hash({"a": 2})

    def test_different_keys_different_hash(self) -> None:
        assert content_hash({"a": 1}) != content_hash({"b": 1})

    def test_different_types_different_hash(self) -> None:
        # string "1" vs integer 1
        assert content_hash("1") != content_hash(1)

    def test_array_order_matters(self) -> None:
        assert content_hash([1, 2, 3]) != content_hash([3, 2, 1])

    def test_nested_difference_detected(self) -> None:
        a = {"x": {"y": 1}}
        b = {"x": {"y": 2}}
        assert content_hash(a) != content_hash(b)


class TestHashKeyOrderIndependence:
    def test_key_order_does_not_affect_hash(self) -> None:
        a = {"b": 2, "a": 1}
        b = {"a": 1, "b": 2}
        assert content_hash(a) == content_hash(b)

    def test_deeply_nested_key_order_independent(self) -> None:
        a = {"outer": {"z": 26, "a": 1}}
        b = {"outer": {"a": 1, "z": 26}}
        assert content_hash(a) == content_hash(b)


class TestHashNullOmission:
    def test_null_value_omitted(self) -> None:
        a = {"x": None, "y": "hi"}
        b = {"y": "hi"}
        assert content_hash(a) == content_hash(b)

    def test_all_null_equals_empty_object(self) -> None:
        a = {"x": None, "y": None}
        b: dict = {}
        assert content_hash(a) == content_hash(b)

    def test_deep_null_omission(self) -> None:
        a = {"top": {"mid": {"gone": None, "kept": 1}}}
        b = {"top": {"mid": {"kept": 1}}}
        assert content_hash(a) == content_hash(b)


class TestHashEdgeCases:
    def test_empty_string(self) -> None:
        h = content_hash("")
        assert len(h) == 64

    def test_null_top_level(self) -> None:
        h = content_hash(None)
        assert len(h) == 64

    def test_true_vs_false_different(self) -> None:
        assert content_hash(True) != content_hash(False)

    def test_integer_zero(self) -> None:
        h = content_hash(0)
        assert len(h) == 64

    def test_unicode_nfc_normalisation_transparent(self) -> None:
        # NFD and NFC forms of the same string should hash identically
        nfd = "cafe\u0301"   # e + combining acute
        nfc = "caf\u00e9"   # precomposed é
        assert content_hash({"key": nfd}) == content_hash({"key": nfc})
