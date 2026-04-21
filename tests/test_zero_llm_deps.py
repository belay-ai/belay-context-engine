"""
CRITICAL INVARIANT TEST: zero LLM provider dependencies.

This test is a CI gate.  It must pass before any release.

Rationale
---------
belay-context-engine is the deterministic core of the Belay Protocol.  It
must NEVER depend on an LLM provider, runtime, or inference framework — not
even transitively.  This enforces the zero-inference invariant at the
dependency level.

If this test fails, an LLM-related package has been introduced into the
dependency graph (directly or transitively).  The fix is to remove that
dependency, not to modify this test.

Forbidden packages (normalised to lowercase, hyphens):
- anthropic
- openai
- google-genai
- google-generativeai
- litellm
- mistralai
- cohere
- mlx
- mlx-lm
- llama-cpp-python
- transformers
- torch
- tensorflow
- sentence-transformers
"""

from __future__ import annotations

import subprocess
import sys

import pytest

# The canonical forbidden list.  Any package whose normalised name starts with
# or exactly matches one of these strings is a violation.
_FORBIDDEN_PREFIXES = [
    "anthropic",
    "openai",
    "google-genai",
    "google-generativeai",
    "litellm",
    "mistralai",
    "cohere",
    "mlx",
    "llama-cpp-python",
    "transformers",
    "torch",
    "tensorflow",
    "sentence-transformers",
]

# Exact names that are violations (catches short names that a prefix match
# might miss or over-match).
_FORBIDDEN_EXACT = {
    "mlx",
    "torch",
    "tensorflow",
    "transformers",
    "cohere",
    "anthropic",
    "openai",
    "litellm",
    "mistralai",
}


def _normalise(name: str) -> str:
    """Normalise a package name: lowercase, replace underscores with hyphens."""
    return name.lower().replace("_", "-")


def _installed_packages() -> list[str]:
    """Return list of normalised installed package names via importlib.metadata."""
    try:
        from importlib.metadata import packages_distributions
        # packages_distributions() -> mapping of top-level module -> [dist name]
        # We want distribution names, not module names.
        import importlib.metadata as ilm
        return [_normalise(dist.metadata["Name"]) for dist in ilm.distributions()]
    except Exception:
        # Fallback: parse `pip list` output
        result = subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=columns"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = result.stdout.splitlines()[2:]  # skip header rows
        packages = []
        for line in lines:
            parts = line.split()
            if parts:
                packages.append(_normalise(parts[0]))
        return packages


def test_no_forbidden_llm_packages() -> None:
    """Assert that no LLM provider or inference package is installed."""
    installed = _installed_packages()
    violations: list[str] = []

    for pkg in installed:
        # Exact match check
        if pkg in _FORBIDDEN_EXACT:
            violations.append(pkg)
            continue
        # Prefix match (catches variants like google-generativeai)
        for prefix in _FORBIDDEN_PREFIXES:
            if pkg == prefix or pkg.startswith(prefix + "-"):
                violations.append(pkg)
                break

    assert not violations, (
        "ZERO-INFERENCE INVARIANT VIOLATED.\n"
        "The following forbidden LLM packages are installed in this environment:\n"
        + "\n".join(f"  - {v}" for v in violations)
        + "\n\n"
        "This is a blocking invariant for belay-context-engine.\n"
        "Remove these dependencies and do not add them back.\n"
        "See pyproject.toml and the Belay zero-inference invariant for details."
    )


def test_belay_context_engine_importable_without_llm_imports() -> None:
    """Verify that importing belay_context_engine does not trigger LLM imports.

    This catches cases where an LLM dep sneaks in as a top-level import
    in the library's own code (e.g. `import anthropic` in __init__.py).
    """
    # Run in a subprocess to get a clean sys.modules state
    code = """
import sys
import belay_context_engine

# Check that none of the forbidden modules were imported as a side effect
forbidden_modules = [
    'anthropic', 'openai', 'litellm', 'cohere', 'mistralai',
    'torch', 'tensorflow', 'transformers', 'sentence_transformers',
    'mlx', 'llama_cpp',
]
violations = [m for m in forbidden_modules if m in sys.modules]
if violations:
    print("VIOLATION:", violations, file=sys.stderr)
    sys.exit(1)
print("OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"Importing belay_context_engine triggered forbidden module imports.\n"
        f"stderr: {result.stderr}"
    )
    assert "OK" in result.stdout


def test_pyproject_toml_has_no_forbidden_deps() -> None:
    """Parse pyproject.toml and assert no forbidden deps in [project.dependencies]."""
    import tomllib
    from pathlib import Path

    pyproject_path = Path(__file__).parent.parent / "pyproject.toml"
    if not pyproject_path.exists():
        pytest.skip("pyproject.toml not found")

    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)

    core_deps: list[str] = data.get("project", {}).get("dependencies", [])
    violations: list[str] = []

    for dep in core_deps:
        # Extract the package name (before any version specifier)
        name = dep.split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip()
        normalised = _normalise(name)
        if normalised in _FORBIDDEN_EXACT:
            violations.append(dep)
            continue
        for prefix in _FORBIDDEN_PREFIXES:
            if normalised == prefix or normalised.startswith(prefix + "-"):
                violations.append(dep)
                break

    assert not violations, (
        "pyproject.toml [project.dependencies] contains forbidden LLM packages:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )
