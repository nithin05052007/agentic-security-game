"""Continue authorized Phase 1 acquisition -> data QA -> capacity -> full matrix.

The existing approved downloader owns acquisition. This coordinator waits for it,
then runs stages sequentially, retaining logs and stopping on real failures. It
does not initialize Git, delete data, or start a later phase.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


def _save(path: Path, state: dict) -> None:
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read(path: Path) -> dict:
    for attempt in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if attempt == 2:
                raise
            time.sleep(1)
    raise RuntimeError("Unreachable JSON retry state")


def retryable_download(download: dict) -> bool:
    """Only resume interrupted transport; integrity/cap/ETag failures need review."""
    return download.get("error_type") in {
        "URLError",
        "TimeoutError",
        "IncompleteRead",
        "ConnectionResetError",
        "RemoteDisconnected",
    } or (
        download.get("error_type") == "ValueError"
        and download.get("error", "").startswith("Incomplete archive response")
    )


def _run(root: Path, folder: Path, name: str, command: list[str], timeout: float) -> None:
    log_path = folder / f"{name}.log"
    if log_path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log_path = folder / f"{name}-{stamp}.log"
    _save(folder / "current-log.json", {"stage": name, "log": str(log_path)})
    with log_path.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(
            command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
    if completed.returncode:
        raise RuntimeError(f"{name} exited {completed.returncode}; inspect {log_path}")


def main() -> int:
    """Run approved Phase 1 stages while recording compact machine-readable status."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Existing pipeline ledger directory")
    parser.add_argument(
        "--wait-hours", type=float, default=6, help="Bounded wait for the already-approved download"
    )
    args = parser.parse_args()
    if not math.isfinite(args.wait_hours) or args.wait_hours <= 0:
        parser.error("wait-hours must be finite and positive")
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.resume.resolve() if args.resume else root / "outputs/phase1-pipeline" / identity
    if not folder.is_relative_to(root / "outputs/phase1-pipeline"):
        parser.error("Pipeline ledger must stay inside project outputs/phase1-pipeline")
    folder.mkdir(parents=True, exist_ok=bool(args.resume))
    state_path = folder / "state.json"
    state = (
        _read(state_path)
        if args.resume
        else {
            "status": "waiting_for_download",
            "identity": identity,
            "scope": "Authorized Phase 1 only; not whole-project completion",
            "git_setup": "Intentionally deferred by human",
            "stages": {},
        }
    )
    if state.get("status") == "failed":
        state.setdefault("previous_failures", []).append(
            {key: state.get(key) for key in ("error_type", "error", "updated_utc")}
        )
        state.pop("error_type", None)
        state.pop("error", None)
    _save(state_path, state)
    raw = root / "data/raw/birdsai-official"
    acquisition = yaml.safe_load(
        (root / "configs/official_real_data.yaml").read_text(encoding="utf-8")
    )
    wait_until = time.monotonic() + args.wait_hours * 3600
    for variable in ("YOLO_CONFIG_DIR", "CUDA_CACHE_PATH", "MPLCONFIGDIR", "TORCH_HOME"):
        cache = folder / "cache" / variable.lower()
        (cache / "Ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    os.environ.update(YOLO_OFFLINE="true", WANDB_MODE="disabled", MPLBACKEND="Agg")
    try:
        while True:
            download = _read(raw / "download_state.json")
            state["downloaded_total_bytes"] = download.get("downloaded_total_bytes", 0)
            state["current_archive"] = download.get("current_archive")
            if download["status"] == "downloaded":
                state["stages"]["download"] = "completed"
                break
            if download["status"] == "failed":
                attempts = state.get("download_retry_count", 0)
                if (
                    not retryable_download(download)
                    or attempts >= acquisition["download_retry_limit"]
                ):
                    raise RuntimeError(
                        "Approved downloader failed: " + download.get("error", "unknown error")
                    )
                remaining = wait_until - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Download retry wait budget expired")
                state.update(status="resuming_download", download_retry_count=attempts + 1)
                state.pop("error", None)
                state.pop("error_type", None)
                _save(state_path, state)
                try:
                    _run(
                        root,
                        folder,
                        f"download-retry-{attempts + 1}",
                        [
                            sys.executable,
                            str(root / "scripts/download_official_real.py"),
                            "--approved",
                        ],
                        remaining,
                    )
                except RuntimeError:
                    if (
                        not retryable_download(_read(raw / "download_state.json"))
                        or attempts + 1 >= acquisition["download_retry_limit"]
                    ):
                        raise
                continue
            if time.monotonic() >= wait_until:
                raise TimeoutError("Bounded wait for the approved archive download expired")
            state["status"] = "waiting_for_download"
            _save(state_path, state)
            time.sleep(30)
        state["status"] = "preparing_official_data"
        _save(state_path, state)
        _run(
            root,
            folder,
            "prepare-data",
            [sys.executable, str(root / "scripts/prepare_official_data.py"), "--extract"],
            2 * 3600,
        )
        conversion = _read(raw / "conversion_state.json")
        if conversion["status"] != "completed":
            raise RuntimeError("Official data conversion did not complete")
        state["stages"]["data"] = "completed"
        state["data_run"] = conversion["run_dir"]
        state["dataset_statistics"] = conversion["statistics"]
        profile = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
        if profile != {
            "dataset_dir": conversion["dataset_dir"],
            "manifest": conversion["manifest"],
        }:
            raise RuntimeError(
                "Primary data profile does not match the verified official conversion"
            )
        if state["stages"].get("capacity") != "completed":
            state["status"] = "checking_official_capacity"
            _save(state_path, state)
            output_root = root / "results/E1_capacity_official"
            previous = set(output_root.glob("*/metrics.json"))
            command = [
                sys.executable,
                "-m",
                "asg.perception.training",
                "--config-name",
                "training_e1",
                "execute=true",
                "model_weights=data/weights/initial/yolo26s.pt",
                "options.imgsz=960",
                "options.epochs=1",
                "max_minutes=15",
                "output_root=results/E1_capacity_official",
                f"dataset_dir={profile['dataset_dir']}",
                f"manifest={profile['manifest']}",
            ]
            _run(root, folder, "official-capacity", command, 25 * 60)
            new = set(output_root.glob("*/metrics.json")) - previous
            if len(new) != 1:
                raise RuntimeError("Capacity stage must create exactly one result")
            metrics_path = new.pop()
            capacity = _read(metrics_path)
            if capacity["status"] != "completed" or capacity["effective_amp"] is not True:
                raise RuntimeError("Capacity fit failed, became partial, or disabled requested AMP")
            with (metrics_path.parent / "fit/results.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream, skipinitialspace=True))
            seconds = float(rows[-1]["time"])
            training_path = root / "configs/training_e1.yaml"
            training = yaml.safe_load(training_path.read_text(encoding="utf-8"))
            # Resource sizing uses validation-only capacity timing, not test scores.
            minutes = max(
                training["max_minutes"],
                math.ceil(seconds * training["options"]["epochs"] * 1.5 / 60) + 15,
            )
            training["max_minutes"] = minutes
            training_path.write_text(yaml.safe_dump(training, sort_keys=False), encoding="utf-8")
            protocol_path = root / "configs/phase1_matrix.yaml"
            protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
            jobs = len(protocol["models"]) * len(protocol["image_sizes"]) * len(protocol["seeds"])
            protocol["max_total_hours"] = max(
                protocol["max_total_hours"], math.ceil(jobs * minutes / 60) + 24
            )
            protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
            state.update(
                capacity_run=str(metrics_path.parent),
                capacity_epoch_seconds=seconds,
                per_training_run_minutes=minutes,
                matrix_total_hours=protocol["max_total_hours"],
            )
            state["stages"]["capacity"] = "completed"
        state["status"] = "running_matrix"
        _save(state_path, state)
        _run(
            root,
            folder,
            "matrix",
            [sys.executable, str(root / "scripts/run_phase1_matrix.py")],
            (state["matrix_total_hours"] + 1) * 3600,
        )
        state["stages"]["matrix"] = "completed"
        state["status"] = "phase1_execution_completed"
        _save(state_path, state)
        print(f"Phase 1 execution completed; acceptance review remains: {state_path}", flush=True)
        return 0
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        _save(state_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
