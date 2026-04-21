"""
Cross-language canonicalization fixture validation test.

Loads every fixture from fixtures/canonicalization/ and asserts:
1. canonicalize(input.json) produces bytes identical to canonical.bytes
2. SHA-256 of canonicalize(input.json) matches sha256.txt exactly

These fixtures are the compatibility proof for cross-language Belay Protocol
implementations (Rust, TypeScript, Go).  Python is the canonical reference
implementation.  If any fixture fails here, the Python implementation has
drifted from the protocol spec — which is a blocking issue.

Fixture structure:
    fixtures/canonicalization/
        000-simple-string/
            input.json       -- JSON payload to canonicalize
            canonical.bytes  -- expected canonical output bytes
            sha256.txt       -- expected SHA-256 hex digest (64 chars)
            description.md   -- one-line description
        001-nested-object/
        ...
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from belay_context_engine.canonicalize import canonicalize

# Locate fixture directory relative to this file
FIXTURES_DIR = (
    Path(__file__).parent.parent / "fixtures" / "canonicalization"
)


def _collect_fixtures() -> list[Path]:
    """Return sorted list of fixture directories."""
    if not FIXTURES_DIR.exists():
        return []
    dirs = sorted(
        d for d in FIXTURES_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    return dirs


FIXTURE_DIRS = _collect_fixtures()
FIXTURE_IDS = [d.name for d in FIXTURE_DIRS]


@pytest.mark.parametrize("fixture_dir", FIXTURE_DIRS, ids=FIXTURE_IDS)
def test_fixture_canonical_bytes(fixture_dir: Path) -> None:
    """Assert canonicalize(input.json) matches canonical.bytes exactly."""
    input_path = fixture_dir / "input.json"
    canonical_path = fixture_dir / "canonical.bytes"

    assert input_path.exists(), f"{fixture_dir.name}: input.json missing"
    assert canonical_path.exists(), f"{fixture_dir.name}: canonical.bytes missing"

    with input_path.open() as f:
        obj = json.load(f)

    expected_bytes = canonical_path.read_bytes()
    produced_bytes = canonicalize(obj)

    assert produced_bytes == expected_bytes, (
        f"{fixture_dir.name}: canonical bytes mismatch.\n"
        f"  Expected : {expected_bytes!r}\n"
        f"  Produced : {produced_bytes!r}"
    )


@pytest.mark.parametrize("fixture_dir", FIXTURE_DIRS, ids=FIXTURE_IDS)
def test_fixture_sha256(fixture_dir: Path) -> None:
    """Assert SHA-256(canonicalize(input.json)) matches sha256.txt exactly."""
    input_path = fixture_dir / "input.json"
    sha256_path = fixture_dir / "sha256.txt"

    assert input_path.exists(), f"{fixture_dir.name}: input.json missing"
    assert sha256_path.exists(), f"{fixture_dir.name}: sha256.txt missing"

    with input_path.open() as f:
        obj = json.load(f)

    expected_hash = sha256_path.read_text().strip()
    assert len(expected_hash) == 64, (
        f"{fixture_dir.name}: sha256.txt must contain a 64-char hex digest, "
        f"got {len(expected_hash)} chars: {expected_hash!r}"
    )

    canonical_bytes = canonicalize(obj)
    produced_hash = hashlib.sha256(canonical_bytes).hexdigest()

    assert produced_hash == expected_hash, (
        f"{fixture_dir.name}: SHA-256 mismatch.\n"
        f"  Expected : {expected_hash}\n"
        f"  Produced : {produced_hash}"
    )


@pytest.mark.parametrize("fixture_dir", FIXTURE_DIRS, ids=FIXTURE_IDS)
def test_fixture_description_exists(fixture_dir: Path) -> None:
    """Assert each fixture has a description.md."""
    desc_path = fixture_dir / "description.md"
    assert desc_path.exists(), (
        f"{fixture_dir.name}: description.md missing. "
        "Every fixture must have a one-line description."
    )
    content = desc_path.read_text().strip()
    assert content, f"{fixture_dir.name}: description.md is empty"


def test_fixture_count() -> None:
    """Assert at least 30 fixtures are present (protocol requirement)."""
    count = len(FIXTURE_DIRS)
    assert count >= 30, (
        f"Fixture pack has only {count} fixtures; "
        "protocol requires at least 30 for cross-language coverage."
    )
