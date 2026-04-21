"""
Generates the canonicalization fixture pack at fixtures/canonicalization/.

Run from the package root:
    python scripts/generate_fixtures.py

Each fixture is a directory with:
    input.json      -- JSON input
    canonical.bytes -- canonical bytes from canonicalize(input)
    sha256.txt      -- SHA-256 hex of canonical bytes
    description.md  -- one-line description
"""

import hashlib
import json
import sys
from pathlib import Path

# Allow running from package root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from belay_context_engine.canonicalize import canonicalize

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "canonicalization"


def make_fixture(
    name: str, input_value: object, description: str
) -> None:
    fixture_dir = FIXTURES_DIR / name
    fixture_dir.mkdir(parents=True, exist_ok=True)

    # Write input.json
    with (fixture_dir / "input.json").open("w") as f:
        json.dump(input_value, f, ensure_ascii=False)

    # Compute canonical bytes
    canonical_bytes = canonicalize(input_value)

    # Write canonical.bytes
    (fixture_dir / "canonical.bytes").write_bytes(canonical_bytes)

    # Write sha256.txt
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    (fixture_dir / "sha256.txt").write_text(digest + "\n")

    # Write description.md
    (fixture_dir / "description.md").write_text(description + "\n")

    print(f"  {name}: {canonical_bytes[:60]!r}  sha256={digest[:12]}...")


FIXTURES = [
    # -----------------------------------------------------------------------
    # Simple scalars
    # -----------------------------------------------------------------------
    ("000-simple-string",
     "hello world",
     "Top-level string scalar"),

    ("001-empty-string",
     "",
     "Empty string"),

    ("002-integer-zero",
     0,
     "Integer zero"),

    ("003-positive-integer",
     42,
     "Positive integer"),

    ("004-negative-integer",
     -7,
     "Negative integer"),

    ("005-float",
     3.14,
     "Floating point number"),

    ("006-boolean-true",
     True,
     "Boolean true"),

    ("007-boolean-false",
     False,
     "Boolean false"),

    ("008-null-top-level",
     None,
     "Top-level null (not omitted at top level — only object-key nulls are omitted)"),

    # -----------------------------------------------------------------------
    # Simple objects
    # -----------------------------------------------------------------------
    ("009-empty-object",
     {},
     "Empty object"),

    ("010-single-key-object",
     {"a": 1},
     "Object with single integer key"),

    ("011-key-ordering",
     {"z": 26, "a": 1, "m": 13},
     "Object keys canonicalized to lexicographic order"),

    ("012-case-sensitive-ordering",
     {"b": 2, "A": 1},
     "Uppercase keys sort before lowercase in RFC 8785 (UTF-16 code-unit order)"),

    ("013-null-key-omission",
     {"present": 1, "absent": None},
     "Null-valued key omitted; non-null key retained"),

    ("014-all-null-keys",
     {"x": None, "y": None},
     "All null keys produce empty object"),

    # -----------------------------------------------------------------------
    # Arrays
    # -----------------------------------------------------------------------
    ("015-empty-array",
     [],
     "Empty array"),

    ("016-single-element-array",
     [1],
     "Array with single integer element"),

    ("017-mixed-type-array",
     [1, "two", True, None, 3.0],
     "Array with mixed types including null (null preserved in arrays)"),

    ("018-nested-array",
     [[1, 2], [3, 4]],
     "2D nested array"),

    ("019-array-of-objects",
     [{"b": 2, "a": 1}, {"d": 4, "c": 3}],
     "Array of objects — each object's keys are canonicalized"),

    # -----------------------------------------------------------------------
    # Nested objects
    # -----------------------------------------------------------------------
    ("020-two-level-nesting",
     {"a": {"b": 1}},
     "Two-level object nesting"),

    ("021-three-level-nesting",
     {"a": {"b": {"c": 42}}},
     "Three-level object nesting"),

    ("022-four-level-nesting",
     {"a": {"b": {"c": {"d": "deep"}}}},
     "Four-level object nesting"),

    ("023-nested-null-omission",
     {"outer": {"inner": None, "keep": 1}, "top_null": None},
     "Null keys omitted at both top and nested levels"),

    ("024-deep-null-omission",
     {"a": {"b": {"c": None, "d": 1}}},
     "Null key omitted at three levels deep"),

    # -----------------------------------------------------------------------
    # Unicode edge cases
    # -----------------------------------------------------------------------
    ("025-nfc-combining-char",
     {"key": "cafe\u0301"},      # NFD: e + combining acute
     "NFD string value normalized to NFC before canonicalization"),

    ("026-nfc-already-nfc",
     {"key": "caf\u00e9"},       # NFC: precomposed é
     "Already-NFC string unchanged after normalization"),

    ("027-emoji",
     {"icon": "\U0001f389"},     # party popper
     "Non-BMP emoji (supplementary plane codepoint)"),

    ("028-zwj-sequence",
     {"emoji": "\U0001f469\u200d\U0001f680"},  # woman + ZWJ + rocket
     "ZWJ emoji sequence (should pass through unchanged; already NFC)"),

    ("029-rtl-arabic",
     {"greeting": "\u0645\u0631\u062d\u0628\u0627"},  # مرحبا
     "Right-to-left Arabic text"),

    ("030-hebrew-text",
     {"text": "\u05e9\u05dc\u05d5\u05dd"},  # שלום
     "Right-to-left Hebrew text"),

    ("031-japanese-text",
     {"msg": "\u3053\u3093\u306b\u3061\u306f"},  # こんにちは
     "Japanese Hiragana"),

    ("032-mixed-scripts",
     {"en": "hello", "ar": "\u0645\u0631\u062d\u0628\u0627", "ja": "\u3053\u3093\u306b\u3061\u306f"},
     "Object with values in multiple writing systems; keys sorted canonically"),

    # -----------------------------------------------------------------------
    # Number edge cases
    # -----------------------------------------------------------------------
    ("033-large-integer-near-2pow53",
     2**53 - 1,
     "Integer near 2^53 (safe integer boundary for IEEE 754 double-precision)"),

    ("034-small-negative-float",
     -0.001,
     "Small negative float"),

    ("035-float-many-decimals",
     1.123456789012345,
     "Float with many significant decimal digits"),

    ("036-integer-one",
     1,
     "Integer one"),

    ("037-integer-minus-one",
     -1,
     "Integer minus one"),

    # -----------------------------------------------------------------------
    # Key ordering edge cases
    # -----------------------------------------------------------------------
    ("038-keys-differ-by-case-only",
     {"Abc": 1, "abc": 2, "ABC": 3},
     "Keys that differ only by case — sorted by Unicode code-point value"),

    ("039-reverse-alpha-input",
     {"z": 3, "y": 2, "x": 1, "a": 0},
     "Keys in reverse alphabetical input order canonicalized to alphabetical"),

    # -----------------------------------------------------------------------
    # Mixed nulls and arrays
    # -----------------------------------------------------------------------
    ("040-array-with-null-elements",
     [None, None, None],
     "Array of all-null elements — nulls preserved in arrays"),

    ("041-object-with-array-value-containing-null",
     {"list": [1, None, 3], "gone": None},
     "Null in array preserved; null-valued object key omitted"),

    # -----------------------------------------------------------------------
    # Memory-like payload (realistic usage)
    # -----------------------------------------------------------------------
    ("042-memory-payload",
     {
         "memory_id": "01J9FXXXXXXXXXXXXXXXXXXXXX",
         "content": "Prefer Python over Node for backend services.",
         "layer": "workflow",
         "tags": ["tech", "preferences"],
         "importance": 0.7,
         "source": None,
     },
     "Realistic memory payload — source=null omitted, keys sorted"),

    ("043-memory-payload-all-fields",
     {
         "content": "The team uses 2-week sprints.",
         "layer": "workflow",
         "memory_id": "01J9FYYYYYYYYYYYYYYYYYY",
         "importance": 0.6,
         "tags": ["process"],
         "source": "mcp_client:claude-desktop",
     },
     "Realistic memory payload with source set — key ordering validated"),

    # -----------------------------------------------------------------------
    # Unicode NFC key normalization
    # -----------------------------------------------------------------------
    ("044-nfd-key",
     {"cafe\u0301": "bar"},   # NFD key: e + combining acute
     "NFD key normalized to NFC before sort (cafe\u0301 -> caf\u00e9)"),

    ("045-empty-array-in-object",
     {"tags": [], "content": "test"},
     "Empty array value — preserved (null omission only strips null-valued keys)"),
]


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating {len(FIXTURES)} fixtures in {FIXTURES_DIR}")
    for name, value, description in FIXTURES:
        make_fixture(name, value, description)
    print(f"\nDone. {len(FIXTURES)} fixtures written.")


if __name__ == "__main__":
    main()
