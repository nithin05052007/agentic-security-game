"""Cross-platform pytest configuration."""

from __future__ import annotations

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Run ASGI tests only on asyncio for predictable backend coverage."""
    return "asyncio"
