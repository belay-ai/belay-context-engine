"""
Test configuration for belay-context-engine.

pytest configuration is also in pyproject.toml:
- testpaths = ["tests"]
- asyncio_mode = "auto"
- coverage via pytest-cov

This conftest.py provides shared fixtures and marks.
"""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: mark test as requiring an external service (e.g. Postgres)"
    )
