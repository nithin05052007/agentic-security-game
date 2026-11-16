"""Unit and integration tests for FastAPI surveillance microservice.

Reference: SPEC §10, TASKS Phase 7.
"""

from __future__ import annotations

import base64
import io
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from asg.serve import api as api_module
from asg.serve.api import app


class _EmptyDetector:
    """Fast deterministic detector stub for API contract tests."""

    def __call__(self, *_args: object, **_kwargs: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(boxes=[])]


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncIterator[AsyncClient]:
    """Exercise the ASGI app without TestClient's Windows portal thread."""
    monkeypatch.setattr(api_module, "YOLO", lambda _path: _EmptyDetector())
    weights = tmp_path / "stub.pt"
    weights.write_bytes(b"stub, not a detector checkpoint")
    monkeypatch.setattr(api_module, "get_model_weights_path", lambda: weights)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as test_client:
            yield test_client


@pytest.mark.anyio
async def test_api_health_endpoint(client: AsyncClient) -> None:
    """Test /health endpoint returns ready status and version."""
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["version"] == "0.7.0"
    assert "model_loaded" in data


def test_health_is_degraded_when_detector_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Health must not report ready when /frame cannot serve detections."""
    monkeypatch.setitem(api_module.state, "model", None)
    health = api_module.get_health()
    assert health.status == "degraded"
    assert health.model_loaded is False
    assert health.device == "unknown"


@pytest.mark.anyio
async def test_api_frame_processing_endpoint(client: AsyncClient) -> None:
    """Test /frame endpoint accepts base64 thermal image and returns calibrated detections."""
    # Create synthetic 640x640 test image
    img = Image.new("RGB", (640, 640), color=(50, 50, 50))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

    payload = {
        "image_base64": b64_str,
        "conf_threshold": 0.15,
    }

    resp = await client.post("/frame", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "detections" in data
    assert "total_detections" in data
    assert "inference_time_ms" in data
    assert data["inference_time_ms"] > 0.0


@pytest.mark.anyio
async def test_api_belief_endpoint(client: AsyncClient) -> None:
    """Test /belief endpoint returns current 2D spatial belief filter state."""
    resp = await client.get("/belief")
    assert resp.status_code == 200
    data = resp.json()
    assert data["grid_height"] == 10
    assert data["grid_width"] == 10
    assert data["num_cells"] == 100
    assert len(data["threat_belief"]) == 100
    assert len(data["animal_valuation"]) == 100
    assert 0 <= data["max_threat_cell"] < 100


@pytest.mark.anyio
async def test_api_patrol_planning_endpoint(client: AsyncClient) -> None:
    """Test /plan endpoint solves security game and returns discrete patrol waypoints."""
    payload = {
        "budget": 2.5,
        "solver": "origami",
    }
    resp = await client.post("/plan", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "coverage" in data
    assert "sampled_patrol_cells" in data
    assert len(data["coverage"]) == 100
    assert data["budget"] == 2.5
    assert len(data["sampled_patrol_cells"]) <= 3
    assert data["solver_time_ms"] > 0.0


@pytest.mark.anyio
async def test_api_reset_endpoint(client: AsyncClient) -> None:
    """Test /reset endpoint successfully re-initializes belief filters."""
    resp = await client.post("/reset")
    assert resp.status_code == 200
    assert resp.json()["status"] == "reset_successful"
