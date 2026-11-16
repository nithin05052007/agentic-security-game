"""Launch the semester DSA demo with Python; no package installation required."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from asg.semester.planner import make_scenario
    from asg.semester.server import create_server, run_and_save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable real YOLO inference on local thermal frames (requires installed detector dependencies)",
    )
    parser.add_argument(
        "--browser", action="store_true", help="Automatically open the studio in your default browser"
    )
    parser.add_argument(
        "--check", action="store_true", help="Compute and log the default scenario, then exit"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.check:
        config = json.loads((root / "configs/semester_demo.json").read_text(encoding="utf-8"))
        print(json.dumps(run_and_save(root, make_scenario(config)), indent=2))
        return
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    try:
        server = create_server(root, args.port, live=args.live)
    except OSError as exc:
        parser.exit(1, f"Cannot start demo: {exc}. Try --port 8766 if the port is occupied.\n")
    print(f"Smart Wildlife Patrol Planner: http://127.0.0.1:{server.server_port}", flush=True)
    if args.browser:
        import threading
        import webbrowser

        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{server.server_port}")).start()
    print("Keep this terminal open. Press Ctrl+C to stop.", flush=True)
    print(
        "Real YOLO replay enabled." if args.live else "DSA-only mode: no GPU or model required.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
