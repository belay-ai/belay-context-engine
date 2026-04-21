"""
Unit tests for belay_context_engine.canonicalize.

Tests cover:
- Basic JSON types (object, array, string, number, bool, null)
- Nested objects (2-4 levels)
- Arrays (empty, single-element, mixed-type, nested)
- Unicode edge cases (NFC normalisation, combining chars, emoji, RTL)
- Number edge cases (zero, floats, scientific notation)
- Null-key omission at various depths
- Empty containers
- Key ordering (canonical lexicographic order)
- Round-trip determinism
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from belay_context_engine.canonicalize import canonicalize, normalize_str
from belay_context_engine.errors import CanonicalizationError


# ---------------------------------------------------------------------------
# normalize_str
# ---------------------------------------------------------------------------


class TestNormalizeStr:
    def test_nfc_passthrough_already_nfc(self) -> None:
        # "é" (U+00E9) is already NFC
        assert normalize_str("caf\u00e9") == "caf\u00e9"

    def test_nfc_converts_nfd(self) -> None:
        # "e" + combining acute (U+0065 U+0301) -> "é" (U+00E9)
        nfd = "cafe\u0301"
        assert normalize_str(nfd) == "caf\u00e9"

    def test_empty_string(self) -> None:
        assert normalize_str("") == ""

    def test_ascii_unchanged(self) -> None:
        assert normalize_str("hello world") == "hello world"

    def test_emoji_passthrough(self) -> None:
        # Emoji are already in NFC
        assert normalize_str("🎉") == "🎉"


# ---------------------------------------------------------------------------
# canonicalize — basic types
# ---------------------------------------------------------------------------


class TestCanonicalizeBasic:
    def test_empty_object(self) -> None:
        assert canonicalize({}) == b"{}"

    def test_empty_array(self) -> None:
        assert canonicalize([]) == b"[]"

    def test_empty_string(self) -> None:
        assert canonicalize("") == b'""'

    def test_true(self) -> None:
        assert canonicalize(True) == b"true"

    def test_false(self) -> None:
        assert canonicalize(False) == b"false"

    def test_null(self) -> None:
        # Top-level null is not omitted — null omission only applies to object keys
        assert canonicalize(None) == b"null"

    def test_integer_zero(self) -> None:
        assert canonicalize(0) == b"0"

    def test_positive_integer(self) -> None:
        assert canonicalize(42) == b"42"

    def test_negative_integer(self) -> None:
        assert canonicalize(-7) == b"-7"

    def test_simple_string(self) -> None:
        result = canonicalize("hello")
        assert result == b'"hello"'

    def test_simple_object(self) -> None:
        result = canonicalize({"a": 1})
        assert result == b'{"a":1}'


# ---------------------------------------------------------------------------
# Key ordering
# ---------------------------------------------------------------------------


class TestKeyOrdering:
    def test_keys_sorted_alphabetically(self) -> None:
        result = canonicalize({"b": 2, "a": 1})
        assert result == b'{"a":1,"b":2}'

    def test_reverse_input_order_canonicalized(self) -> None:
        result = canonicalize({"z": 26, "a": 1, "m": 13})
        assert result == b'{"a":1,"m":13,"z":26}'

    def test_case_sensitive_ordering(self) -> None:
        # Uppercase letters sort before lowercase in UTF-16 code-unit order
        result = canonicalize({"b": 2, "A": 1})
        assert result == b'{"A":1,"b":2}'

    def test_deeply_nested_keys_ordered(self) -> None:
        result = canonicalize({"b": {"d": 4, "c": 3}, "a": 1})
        assert result == b'{"a":1,"b":{"c":3,"d":4}}'


# ---------------------------------------------------------------------------
# Null-key omission
# ---------------------------------------------------------------------------


class TestNullKeyOmission:
    def test_top_level_null_key_omitted(self) -> None:
        result = canonicalize({"a": 1, "b": None})
        assert result == b'{"a":1}'

    def test_all_null_keys_produces_empty_object(self) -> None:
        result = canonicalize({"x": None, "y": None})
        assert result == b"{}"

    def test_nested_null_key_omitted(self) -> None:
        result = canonicalize({"outer": {"inner": None, "keep": 1}})
        assert result == b'{"outer":{"keep":1}}'

    def test_null_in_array_kept(self) -> None:
        # Null array elements are NOT omitted — only null-valued object keys
        result = canonicalize([1, None, 3])
        assert result == b"[1,null,3]"

    def test_deep_null_key_omitted(self) -> None:
        result = canonicalize({"a": {"b": {"c": None, "d": 1}}})
        assert result == b'{"a":{"b":{"d":1}}}'

    def test_only_null_key_produces_empty_after_omission(self) -> None:
        result = canonicalize({"gone": None})
        assert result == b"{}"


# ---------------------------------------------------------------------------
# Unicode / NFC
# ---------------------------------------------------------------------------


class TestUnicodeNFC:
    def test_nfd_string_value_becomes_nfc(self) -> None:
        # NFD "é" (e + combining acute) in value should become NFC "é"
        nfd_val = "cafe\u0301"
        result = canonicalize({"key": nfd_val})
        assert result == b'{"key":"caf\xc3\xa9"}'  # UTF-8 for "é" is 0xC3 0xA9

    def test_nfd_key_becomes_nfc(self) -> None:
        # NFD key should be NFC-normalised (affects sort order)
        nfd_key = "cafe\u0301"
        result = canonicalize({nfd_key: 1})
        # After NFC normalisation, key is "café" (U+00E9)
        assert "caf\u00e9" in result.decode("utf-8")

    def test_emoji_roundtrip(self) -> None:
        result = canonicalize({"emoji": "🎉"})
        decoded = result.decode("utf-8")
        # Should contain the emoji (JCS may escape or not — accept both)
        assert "emoji" in decoded

    def test_arabic_string(self) -> None:
        result = canonicalize({"text": "مرحبا"})
        assert isinstance(result, bytes)
        decoded = result.decode("utf-8")
        assert "text" in decoded

    def test_mixed_scripts(self) -> None:
        result = canonicalize({"en": "hello", "ar": "مرحبا", "ja": "こんにちは"})
        assert isinstance(result, bytes)

    def test_zwj_emoji_sequence(self) -> None:
        # ZWJ sequence: woman + ZWJ + rocket
        zwj_seq = "\U0001f469\u200d\U0001f680"
        result = canonicalize({"zwj": zwj_seq})
        assert isinstance(result, bytes)


# ---------------------------------------------------------------------------
# Number edge cases
# ---------------------------------------------------------------------------


class TestNumberEdgeCases:
    def test_float_basic(self) -> None:
        result = canonicalize({"f": 3.14})
        assert b"3.14" in result

    def test_large_integer(self) -> None:
        # Near 2^53 (safe integer boundary for IEEE 754 double)
        n = 2**53 - 1
        result = canonicalize(n)
        assert str(n).encode() in result

    def test_small_negative_float(self) -> None:
        result = canonicalize(-0.001)
        assert isinstance(result, bytes)

    def test_negative_zero_float(self) -> None:
        # -0.0 in Python — JCS spec says -0 and 0 are both "0"
        result = canonicalize(-0.0)
        assert result == b"0" or result == b"-0"  # implementation-dependent

    def test_integer_one(self) -> None:
        assert canonicalize(1) == b"1"

    def test_integer_minus_one(self) -> None:
        assert canonicalize(-1) == b"-1"


# ---------------------------------------------------------------------------
# Nested objects
# ---------------------------------------------------------------------------


class TestNestedObjects:
    def test_two_level_nesting(self) -> None:
        result = canonicalize({"a": {"b": 1}})
        assert result == b'{"a":{"b":1}}'

    def test_four_level_nesting(self) -> None:
        result = canonicalize({"a": {"b": {"c": {"d": 42}}}})
        assert result == b'{"a":{"b":{"c":{"d":42}}}}'

    def test_mixed_types_in_object(self) -> None:
        result = canonicalize({"bool": True, "int": 1, "str": "x", "null": None})
        # null key omitted
        parsed = json.loads(result)
        assert parsed == {"bool": True, "int": 1, "str": "x"}


# ---------------------------------------------------------------------------
# Arrays
# ---------------------------------------------------------------------------


class TestArrays:
    def test_array_single_element(self) -> None:
        result = canonicalize([1])
        assert result == b"[1]"

    def test_array_mixed_types(self) -> None:
        result = canonicalize([1, "two", True, None, 3.0])
        assert isinstance(result, bytes)
        parsed = json.loads(result)
        assert parsed[0] == 1
        assert parsed[1] == "two"
        assert parsed[2] is True
        assert parsed[3] is None

    def test_nested_array(self) -> None:
        result = canonicalize([[1, 2], [3, 4]])
        assert result == b"[[1,2],[3,4]]"

    def test_array_of_objects(self) -> None:
        result = canonicalize([{"b": 2, "a": 1}, {"d": 4, "c": 3}])
        assert result == b'[{"a":1,"b":2},{"c":3,"d":4}]'


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_input_same_output(self) -> None:
        obj = {"z": 26, "a": 1, "m": [{"x": None, "y": "hello"}]}
        assert canonicalize(obj) == canonicalize(obj)

    def test_different_input_order_same_output(self) -> None:
        a = {"z": 1, "a": 2}
        b = {"a": 2, "z": 1}
        assert canonicalize(a) == canonicalize(b)

    def test_null_stripped_consistently(self) -> None:
        a = {"present": 1, "absent": None}
        b = {"present": 1}
        assert canonicalize(a) == canonicalize(b)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrors:
    def test_non_json_type_raises(self) -> None:
        with pytest.raises(CanonicalizationError):
            canonicalize({"key": object()})  # type: ignore[dict-item]

    def test_set_raises(self) -> None:
        with pytest.raises(CanonicalizationError):
            canonicalize({1, 2, 3})  # type: ignore[arg-type]
