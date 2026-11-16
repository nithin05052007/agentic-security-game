"""Production smoke test suite for FastAPI microservice.

Reference: Stage F3 Deployment.
Calls /health, /frame, /belief, /plan, and /reset sequentially, verifying
HTTP 200, valid response schemas, and error-free execution.
Can be run via pytest or directly as a standalone script:
    python tests/smoke/test_endpoints.py
"""

from __future__ import annotations

import asyncio
import base64
import io
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from asg.serve import api as api_module
from asg.serve.api import app


class _EmptyDetector:
    """Fast deterministic detector stub for endpoint-contract smoke tests."""

    def __call__(self, *_args: object, **_kwargs: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(boxes=[])]


@pytest.mark.anyio
async def test_smoke_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Pytest wrapper for smoke test suite."""
    monkeypatch.setattr(api_module, "YOLO", lambda _path: _EmptyDetector())
    weights = tmp_path / "stub.pt"
    weights.write_bytes(b"stub, not a detector checkpoint")
    monkeypatch.setattr(api_module, "get_model_weights_path", lambda: weights)
    await run_smoke_tests()


async def run_smoke_tests() -> None:
    print("Running ASG Surveillance Microservice Smoke Tests...")
    t0 = time.perf_counter()

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Health check
            r_health = await client.get("/health")
            assert r_health.status_code == 200, f"Health check failed: {r_health.text}"
            data_health = r_health.json()
            assert data_health["status"] == "healthy"
            print(
                f"  [PASS] /health: status={data_health['status']}, "
                f"version={data_health['version']}"
            )

            # 2. Reset belief filter
            r_reset = await client.post("/reset")
            assert r_reset.status_code == 200, f"Reset failed: {r_reset.text}"
            print("  [PASS] /reset: belief filter initialized")

            # 3. Process synthetic thermal frame
            img = Image.new("RGB", (640, 640), color=(60, 60, 60))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

            r_frame = await client.post(
                "/frame", json={"image_base64": b64_img, "conf_threshold": 0.15}
            )
            assert r_frame.status_code == 200, f"Frame processing failed: {r_frame.text}"
            data_frame = r_frame.json()
            print(
                f"  [PASS] /frame: {data_frame['total_detections']} detections in "
                f"{data_frame['inference_time_ms']:.1f}ms"
            )

            # 4. Query spatial belief
            r_belief = await client.get("/belief")
            assert r_belief.status_code == 200, f"Belief query failed: {r_belief.text}"
            data_belief = r_belief.json()
            assert len(data_belief["threat_belief"]) == 100
            print(
                f"  [PASS] /belief: grid={data_belief['grid_height']}x"
                f"{data_belief['grid_width']}, max_threat_cell={data_belief['max_threat_cell']}"
            )

            # 5. Compute patrol plan
            r_plan = await client.post("/plan", json={"budget": 2.0, "solver": "origami"})
            assert r_plan.status_code == 200, f"Planning failed: {r_plan.text}"
            data_plan = r_plan.json()
            assert len(data_plan["sampled_patrol_cells"]) > 0
            print(
                f"  [PASS] /plan: allocated waypoints={data_plan['sampled_patrol_cells']} "
                f"in {data_plan['solver_time_ms']:.2f}ms"
            )

    elapsed = (time.perf_counter() - t0) * 1000.0
    print(f"\nALL SMOKE TESTS PASSED in {elapsed:.1f}ms!")


if __name__ == "__main__":
    try:
        asyncio.run(run_smoke_tests())
    except Exception as exc:
        print(f"\nSMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
