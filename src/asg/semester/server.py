"""Standard-library localhost server and logged course-demo runs."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from asg.semester.planner import make_scenario, plan_patrol
from asg.utils.provenance import save_source_snapshot, source_hash

logger = logging.getLogger(__name__)


def run_and_save(
    root: Path, scenario: dict[str, Any], *, result: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Execute a course scenario and retain genuine input/code/output provenance.

    Args:
        root: Project directory.
        scenario: Synthetic input grid to plan.
        result: Optional already-timed forest game result to record.

    Returns:
        Computed plan plus measured latency and a relative logged-run path.
    """
    started = time.perf_counter()
    if result is None:
        result = plan_patrol(scenario)
        result["planning_ms"] = (time.perf_counter() - started) * 1000
    files = [
        *sorted((root / "src/asg/semester").glob("*.py")),
        root / "src/asg/semester/index.html",
        root / "scripts/run_semester_demo.py",
        root / "configs/semester_demo.json",
        root / "src/asg/utils/provenance.py",
    ]
    if (root / "configs/semester_live.json").is_file():
        files.append(root / "configs/semester_live.json")
    for pattern in ("*.js", "*.css", "*.html"):
        files.extend((root / "src/asg/semester").glob(pattern))
    if result.get("kind") == "forest":
        files.extend((root / "src/asg/game").glob("*.py"))
    manifest = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    config = {"scenario": scenario, "source_hash": source_hash(manifest)}
    digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = root / "results/semester-demo" / stamp
    run.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "completed",
        "seed": scenario.get("seed"),
        "config_hash": digest,
        "git_sha": None,
        "source_hash": config["source_hash"],
        "provenance_mode": "source_snapshot",
        "plan": result,
    }
    (run / "config.yaml").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (run / "metrics.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (run / "git_sha.txt").write_text("UNAVAILABLE: Git deferred by human\n", encoding="utf-8")
    (run / "env.txt").write_text(
        f"python={platform.python_version()}\nplatform={platform.platform()}\nDependencies: Python standard library only\n",
        encoding="utf-8",
    )
    if "source_frame" in scenario or result.get("kind") == "forest":
        import importlib.metadata

        with (run / "env.txt").open("a", encoding="utf-8") as stream:
            stream.write("Optional inference / game dependencies:\n")
            packages = (
                ("numpy", "scipy")
                if result.get("kind") == "forest"
                else ("torch", "ultralytics", "opencv-python")
            )
            for package in packages:
                try:
                    version = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    version = "unavailable (optional feature)"
                stream.write(f"{package}=={version}\n")
    save_source_snapshot(root, run, manifest)
    return {**result, "run_directory": run.relative_to(root).as_posix()}


def create_server(root: Path, port: int = 8765, *, live: bool = False) -> ThreadingHTTPServer:
    """Create the loopback-only demo HTTP service (SEMESTER_SCOPE).

    Args:
        root: Project folder with course configuration and frontend.
        port: Local TCP port; zero requests an available ephemeral port in tests.
        live: Enable optional real YOLO replay using installed detector dependencies.

    Returns:
        Server instance; the caller controls serve_forever and shutdown.
    """
    config = json.loads((root / "configs/semester_demo.json").read_text(encoding="utf-8"))
    studio = root / "src/asg/semester/studio.html"
    page = (studio if studio.is_file() else root / "src/asg/semester/index.html").read_bytes()
    replay: Any = None
    vision: Any = None
    replay_error: str | None = None
    if live:
        try:
            from asg.semester.live import ThermalReplay

            replay = ThermalReplay(root)
        except (ImportError, ValueError, OSError) as exc:
            replay_error = str(exc)
        from asg.semester.vision import VisionInputs

        vision = VisionInputs(root, replay)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, data: Any, *, html: bool = False) -> None:
            content = data if html else json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8" if html else "application/json; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/":
                self.respond(200, page, html=True)
            elif url.path in {"/studio.js", "/studio.css", "/classic"}:
                name = {
                    "/studio.js": "studio.js",
                    "/studio.css": "studio.css",
                    "/classic": "classic.html",
                }[url.path]
                path = root / "src/asg/semester" / name
                if not path.is_file():
                    self.respond(404, {"error": "Studio asset unavailable"})
                    return
                content = path.read_bytes()
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    {
                        "studio.js": "text/javascript; charset=utf-8",
                        "studio.css": "text/css; charset=utf-8",
                        "classic.html": "text/html; charset=utf-8",
                    }[name],
                )
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
            elif url.path == "/api/forest/default":
                from asg.semester.forest import default_forest

                self.respond(200, default_forest())
            elif url.path == "/api/vision/info":
                self.respond(
                    200,
                    vision.info()
                    if vision is not None
                    else {
                        "models": [],
                        "error": "Launch START_YOLO_DEMO.bat for real model input modes",
                    },
                )
            elif url.path == "/api/health":
                self.respond(
                    200, {"status": "ready", "mode": "semester_dsa", "requires_gpu": False}
                )
            elif url.path == "/api/live/info":
                self.respond(
                    200,
                    replay.info()
                    if replay is not None
                    else {
                        "available": False,
                        "error": replay_error
                        or "Start with venv-gpu/Scripts/python.exe scripts/run_semester_demo.py --live to enable actual YOLO replay.",
                    },
                )
            elif url.path == "/api/scenario":
                try:
                    seed = int(parse_qs(url.query).get("seed", [str(config["seed"])])[0])
                    if not 0 <= seed < 2**32:
                        raise ValueError("Seed must be an unsigned 32-bit integer")
                    self.respond(200, make_scenario({**config, "seed": seed}))
                except ValueError as exc:
                    self.respond(400, {"error": str(exc)})
            else:
                self.respond(404, {"error": "Unknown demo endpoint"})

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            port = cast(ThreadingHTTPServer, self.server).server_port
            allowed_origins = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            }
            if origin and origin not in allowed_origins:
                self.respond(
                    403, {"error": "Only this localhost studio may issue interactive requests"}
                )
                return
            if self.path not in {
                "/api/plan",
                "/api/live/frame",
                "/api/vision/image",
                "/api/forest/plan",
                "/api/forest/step",
                "/api/vision/camera/start",
                "/api/vision/camera/frame",
                "/api/vision/camera/stop",
            }:
                self.respond(404, {"error": "Unknown demo endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= (4500000 if self.path == "/api/vision/image" else 256000):
                    raise ValueError("Request must contain a bounded JSON scenario")
                scenario = json.loads(self.rfile.read(length))
                if not isinstance(scenario, dict):
                    raise ValueError("Scenario must be a JSON object")
                if self.path.startswith("/api/vision/camera/"):
                    if vision is None:
                        self.respond(
                            503, {"error": "Start the YOLO-enabled launcher to use the camera"}
                        )
                    elif self.path.endswith("/start"):
                        self.respond(200, vision.start_camera())
                    elif self.path.endswith("/stop"):
                        self.respond(200, vision.stop_camera())
                    else:
                        self.respond(200, vision.camera_frame(scenario))
                elif self.path == "/api/forest/plan":
                    from asg.semester.forest import plan_forest

                    self.respond(200, run_and_save(root, scenario, result=plan_forest(scenario)))
                elif self.path == "/api/forest/step":
                    from asg.semester.forest import step_forest

                    self.respond(200, step_forest(scenario))
                elif self.path == "/api/vision/image":
                    if vision is None:
                        self.respond(
                            503,
                            {
                                "error": "Real vision mode is not enabled; launch START_YOLO_DEMO.bat"
                            },
                        )
                    else:
                        self.respond(200, vision.infer(scenario))
                elif self.path == "/api/live/frame":
                    if replay is None:
                        self.respond(
                            503, {"error": replay_error or "Optional live YOLO mode is not enabled"}
                        )
                    else:
                        self.respond(200, replay.frame(scenario))
                else:
                    self.respond(200, run_and_save(root, scenario))
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, {"error": str(exc)})
            except OSError:
                logger.exception("Cannot save course demo run")
                self.respond(500, {"error": "Could not save run; check the server terminal"})
            except RuntimeError as exc:
                logger.exception("Optional YOLO replay failed")
                self.respond(500, {"error": str(exc)})
            except ImportError:
                self.respond(
                    503,
                    {
                        "error": "This feature needs the existing detector/scientific Python environment"
                    },
                )

        def log_message(self, message: str, *args: Any) -> None:
            logger.info(message, *args)

    class StudioServer(ThreadingHTTPServer):
        def server_close(self) -> None:
            if vision is not None:
                vision.stop_camera()
            super().server_close()

    return StudioServer(("127.0.0.1", port), Handler)
