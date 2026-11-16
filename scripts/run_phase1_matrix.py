"""Authorized sequential Phase 1 fits, validation selection, evaluation and reports.

No Git setup, silent protocol changes, or parallel GPU fits. Each worker has a
hard timeout and writes its own source/input provenance. A failed/partial job
stops the matrix for inspection. State is retained for monitoring and resumption.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from asg.perception.training import _hash_file, prepare_training
from asg.utils.config import get_repo_root
from asg.utils.provenance import (
    save_source_snapshot,
    source_hash,
    source_manifest,
    verify_source_snapshot,
)


def _save(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _job(root: Path, folder: Path, kind: str, cfg: dict, timeout: float) -> dict:
    cfg_path, result_path = folder / f"{kind}-config.json", folder / f"{kind}-return.json"
    _save(cfg_path, cfg)
    output_root = (root / cfg["output_root"]).resolve()
    if not output_root.is_relative_to(root / "results"):
        raise ValueError("Job output must stay inside project results")
    previous = set(output_root.glob("*/metrics.json"))
    try:
        with (folder / f"{kind}.log").open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts/run_phase1_job.py"),
                    kind,
                    str(cfg_path),
                    str(result_path),
                ],
                cwd=root,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        if completed.returncode:
            raise RuntimeError(f"{kind} worker exited {completed.returncode}; see {folder}")
    except (subprocess.TimeoutExpired, RuntimeError) as exc:
        for path in set(output_root.glob("*/metrics.json")) - previous:
            saved_config = yaml.safe_load((path.parent / "config.yaml").read_text(encoding="utf-8"))
            requested = saved_config.get("requested_config", saved_config.get("config"))
            record = json.loads(path.read_text(encoding="utf-8"))
            if requested == cfg and record.get("status") == "started":
                record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                _save(path, record)
        raise
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["status"] != "completed":
        raise RuntimeError(
            f"{kind} was {result['status']}; partial runs cannot continue the matrix"
        )
    return result


def _select(root: Path, fits: list[dict], snapshot: dict[str, str], identity: str) -> Path:
    """Freeze downstream selection before any test score is computed."""
    groups: dict[tuple[str, int], list[dict]] = {}
    for fit in fits:
        groups.setdefault((fit["model"], fit["imgsz"]), []).append(fit)
    summary = []
    for (model, size), group in sorted(groups.items()):
        scores = [
            float(fit["result"]["validation_metrics"]["metrics/mAP50-95(B)"]) for fit in group
        ]
        if len(group) < 3 or not all(math.isfinite(score) for score in scores):
            raise ValueError("Selection requires at least three finite validation scores per cell")
        summary.append(
            {
                "model": model,
                "imgsz": size,
                "mean_validation_AP50_95": statistics.mean(scores),
                "scores": scores,
                "seeds": [fit["seed"] for fit in group],
            }
        )
    chosen = max(summary, key=lambda item: item["mean_validation_AP50_95"])
    members = groups[(chosen["model"], chosen["imgsz"])]
    median = statistics.median(chosen["scores"])
    representative = min(
        members,
        key=lambda fit: (
            abs(fit["result"]["validation_metrics"]["metrics/mAP50-95(B)"] - median),
            fit["seed"],
        ),
    )
    selection = root / "results/E1_selection" / identity
    selection.mkdir(parents=True, exist_ok=False)
    manifest = {
        str(Path(fit["result"]["run_dir"]).relative_to(root) / "metrics.json"): _hash_file(
            Path(fit["result"]["run_dir"]) / "metrics.json"
        )
        for fit in fits
    }
    config = {
        "seed": 0,
        "source_hash": source_hash(snapshot),
        "input_metrics": manifest,
        "selection_rule": "Highest mean validation AP50:95; sorted cell tie break; median-scoring seed representative with lowest-seed tie break",
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    (selection / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (selection / "git_sha.txt").write_text(
        "UNAVAILABLE: Git deferred by the human\n", encoding="utf-8"
    )
    (selection / "env.txt").write_bytes(
        (Path(fits[0]["result"]["run_dir"]) / "env.txt").read_bytes()
    )
    save_source_snapshot(root, selection, snapshot)
    _save(
        selection / "metrics.json",
        {
            "status": "completed",
            "seed": 0,
            "git_sha": None,
            "provenance_mode": "source_snapshot",
            "source_hash": source_hash(snapshot),
            "config_hash": config_hash,
            "validation_groups": summary,
            "selected_cell": chosen,
            "representative_checkpoint": representative["result"]["best_checkpoint"],
            "ensemble_checkpoints": [fit["result"]["best_checkpoint"] for fit in members],
            "scope": "Validation-only selection before test; training seed variation is not a population/significance claim",
        },
    )
    return selection


def main() -> int:
    """Run the frozen protocol, saving progress suitable for a quiet monitor."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", type=Path, help="Existing ledger directory; completed jobs are verified"
    )
    args = parser.parse_args()
    root = get_repo_root().resolve()
    protocol = yaml.safe_load((root / "configs/phase1_matrix.yaml").read_text(encoding="utf-8"))
    if any(
        not isinstance(model, str) or not re.fullmatch(r"[a-z0-9]+", model)
        for model in protocol["models"]
    ):
        raise ValueError("Model names must be simple local checkpoint stems")
    if len(set(protocol["seeds"])) < 3 or len(set(protocol["seeds"])) != len(protocol["seeds"]):
        raise ValueError("Require at least three distinct training seeds")
    cells = list(itertools.product(protocol["models"], protocol["image_sizes"], protocol["seeds"]))
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.resume.resolve() if args.resume else root / "outputs/phase1-matrix" / identity
    if not folder.is_relative_to(root / "outputs/phase1-matrix"):
        parser.error("Ledger must stay inside outputs/phase1-matrix")
    folder.mkdir(parents=True, exist_ok=bool(args.resume))
    snapshot = source_manifest(root)
    digest = source_hash(snapshot)
    state_path = folder / "state.json"
    if args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["source_hash"] != digest:
            raise RuntimeError(
                "Frozen matrix source/configuration changed; inspect before resuming"
            )
        identity = state["identity"]
    else:
        state = {
            "identity": identity,
            "source_hash": digest,
            "status": "preparing",
            "git_sha": None,
            "provenance_mode": "source_snapshot",
            "jobs": [],
            "protocol": protocol,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Phase 1 matrix only; not whole-project completion",
        }
        save_source_snapshot(root, folder, snapshot)
    _save(state_path, state)
    for variable in ("YOLO_CONFIG_DIR", "CUDA_CACHE_PATH", "MPLCONFIGDIR", "TORCH_HOME"):
        cache = folder / "cache" / variable.lower()
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "Ultralytics").mkdir(exist_ok=True)
        os.environ[variable] = str(cache)
    os.environ.update(YOLO_OFFLINE="true", WANDB_MODE="disabled", MPLBACKEND="Agg")
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        base = OmegaConf.to_container(
            compose(config_name=protocol["training_config"]), resolve=True, throw_on_missing=True
        )
    if not isinstance(base, dict):
        raise ValueError("Expected training configuration")
    data_profile = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    base.update(dataset_dir=data_profile["dataset_dir"], manifest=data_profile["manifest"])
    started = time.monotonic()
    elapsed = (
        datetime.now(timezone.utc) - datetime.fromisoformat(state["created_utc"])
    ).total_seconds()
    deadline = started + protocol["max_total_hours"] * 3600 - elapsed
    fits = []
    try:
        for index, (model, size, seed) in enumerate(cells):
            if source_hash(source_manifest(root)) != digest:
                raise RuntimeError("Source/configuration changed during the frozen matrix")
            cfg = copy.deepcopy(base)
            cfg.update(
                model_weights=f"data/weights/initial/{model}.pt",
                seed=seed,
                execute=True,
                output_root=f"results/E1_training/{model}_{size}/seed_{seed}",
            )
            cfg["options"]["imgsz"] = size
            plan = prepare_training(cfg, root)
            job_folder = folder / f"job_{index:02d}_{model}_{size}_{seed}"
            job_folder.mkdir(exist_ok=True)
            if index >= len(state["jobs"]):
                state["jobs"].append(
                    {"model": model, "imgsz": size, "seed": seed, "status": "planned"}
                )
            job = state["jobs"][index]
            state.update(
                status="training",
                current_job=index,
                total_training_jobs=len(cells),
                updated_utc=datetime.now(timezone.utc).isoformat(),
            )
            _save(state_path, state)
            if job.get("status") == "completed":
                result = job["result"]
                if (
                    json.loads(
                        (Path(result["run_dir"]) / "metrics.json").read_text(encoding="utf-8")
                    )
                    != result
                ):
                    raise RuntimeError("Completed run record changed")
                if result["config_hash"] != plan["config_hash"]:
                    raise RuntimeError("Completed job configuration changed")
                verify_source_snapshot(Path(result["run_dir"]), digest)
                if _hash_file(Path(result["best_checkpoint"])) != result["best_checkpoint_sha256"]:
                    raise RuntimeError("Completed checkpoint changed")
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Matrix reached its configured total time budget")
                job["status"] = "running"
                _save(state_path, state)
                result = _job(
                    root,
                    job_folder,
                    "train",
                    cfg,
                    min((cfg["max_minutes"] + protocol["worker_grace_minutes"]) * 60, remaining),
                )
                job.update(status="completed", result=result)
                _save(state_path, state)
            fits.append({"model": model, "imgsz": size, "seed": seed, "result": result})
            print(
                f"Completed training {index + 1}/{len(cells)}: {model} {size}px seed={seed}",
                flush=True,
            )
        selection = root / "results/E1_selection" / identity
        if not selection.exists():
            selection = _select(root, fits, snapshot, identity)
        state.update(status="evaluating", selection=str(selection))
        _save(state_path, state)
        for index, fit in enumerate(fits):
            if source_hash(source_manifest(root)) != digest:
                raise RuntimeError("Source/configuration changed before evaluation")
            job = state["jobs"][index]
            if job.get("evaluation", {}).get("status") == "completed":
                continue
            evaluation = {
                "training_run": Path(fit["result"]["run_dir"]).relative_to(root).as_posix(),
                "output_root": "results/E1",
                "seed": fit["seed"],
                "max_minutes": protocol["evaluation_max_minutes"],
                "execute": True,
                "provenance_mode": "source_snapshot",
                "options": {**protocol["evaluation_options"], "imgsz": fit["imgsz"]},
            }
            job_folder = folder / f"job_{index:02d}_{fit['model']}_{fit['imgsz']}_{fit['seed']}"
            job["evaluation"] = _job(
                root, job_folder, "evaluate", evaluation, protocol["evaluation_hard_minutes"] * 60
            )
            state.update(
                current_evaluation=index, updated_utc=datetime.now(timezone.utc).isoformat()
            )
            _save(state_path, state)
        for module in ("asg.eval.plots", "asg.eval.tables"):
            subprocess.run([sys.executable, "-m", module], cwd=root, check=True, timeout=900)
        state.update(status="matrix_completed", updated_utc=datetime.now(timezone.utc).isoformat())
        _save(state_path, state)
        print(f"Matrix completed; ledger: {state_path}", flush=True)
        return 0
    except Exception as exc:
        state.update(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        _save(state_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
