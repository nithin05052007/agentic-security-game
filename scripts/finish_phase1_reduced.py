"""Finish the human-approved reduced E1 scope without launching training fits.

The human chose three completed YOLO26n/640 seeds instead of the 18-fit matrix.
Preserve the original ledger, all checkpoints, and any interrupted run records.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_phase1_matrix import _job, _save, _select

from asg.perception.evaluation import prepare_evaluation
from asg.perception.training import _hash_file
from asg.utils.config import get_repo_root
from asg.utils.provenance import source_manifest, verify_source_snapshot


def main() -> int:
    """Verify the three archived fits, select on validation, and evaluate once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    root = get_repo_root().resolve()
    matrix = (root / args.matrix).resolve()
    if not matrix.is_relative_to(root / "outputs/phase1-matrix"):
        parser.error("Matrix must be inside project outputs/phase1-matrix")
    original = json.loads((matrix / "state.json").read_text(encoding="utf-8"))
    fits = [
        job
        for job in original["jobs"]
        if job["model"] == "yolo26n"
        and job["imgsz"] == 640
        and job["seed"] in (17, 29, 43)
        and job["status"] == "completed"
    ]
    if sorted(fit["seed"] for fit in fits) != [17, 29, 43]:
        raise ValueError("All three authorized completed seed runs are required")
    for fit in fits:
        result = fit["result"]
        run = Path(result["run_dir"])
        if json.loads((run / "metrics.json").read_text(encoding="utf-8")) != result:
            raise ValueError("Archived training record changed")
        verify_source_snapshot(run, original["source_hash"])
        if _hash_file(Path(result["best_checkpoint"])) != result["best_checkpoint_sha256"]:
            raise ValueError("Archived checkpoint changed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = (
        (root / args.resume).resolve() if args.resume else root / "outputs/phase1-reduced" / stamp
    )
    if not folder.is_relative_to(root / "outputs/phase1-reduced"):
        parser.error("Reduced ledger must stay inside project outputs/phase1-reduced")
    folder.mkdir(parents=True, exist_ok=bool(args.resume))
    state_path = folder / "state.json"
    if args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") == "failed":
            state.setdefault("previous_failures", []).append(
                {key: state.pop(key, None) for key in ("error_type", "error")}
            )
    else:
        state = {
            "identity": "reduced-" + stamp,
            "status": "preparing",
            "original_matrix": str(matrix),
            "authorization": "Human selected: Finish Phase 1 sooner using the three completed YOLO26n/640 runs; document omitted comparisons",
            "scope": "Fixed model/resolution by human scope decision; no model-family or resolution superiority claim",
            "omitted": "YOLO26s and YOLO11n comparisons; complete 960px comparison. Preserve extra completed and interrupted fits, exclude them from the primary three-seed report.",
            "evaluations": [],
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    _save(state_path, state)
    for variable in ("YOLO_CONFIG_DIR", "CUDA_CACHE_PATH", "MPLCONFIGDIR", "TORCH_HOME"):
        cache = folder / "cache" / variable.lower()
        (cache / "Ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    os.environ.update(YOLO_OFFLINE="true", WANDB_MODE="disabled", MPLBACKEND="Agg")
    snapshot = source_manifest(root)
    try:
        selection = root / "results/E1_selection" / state["identity"]
        if not selection.exists():
            selection = _select(root, fits, snapshot, state["identity"])
            record_path = selection / "metrics.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record.update(
                scope=state["scope"], authorization=state["authorization"], omitted=state["omitted"]
            )
            _save(record_path, record)
        state.update(status="evaluating", selection=str(selection))
        _save(state_path, state)
        for index, fit in enumerate(fits):
            evaluation = {
                "training_run": Path(fit["result"]["run_dir"]).relative_to(root).as_posix(),
                "output_root": "results/E1",
                "seed": fit["seed"],
                "max_minutes": 15,
                "execute": True,
                "provenance_mode": "source_snapshot",
                "options": {**original["protocol"]["evaluation_options"], "imgsz": 640},
            }
            plan = prepare_evaluation(evaluation, root)
            if index < len(state["evaluations"]):
                saved = state["evaluations"][index]
                if saved["config_hash"] != plan["config_hash"]:
                    raise ValueError("Evaluation source or configuration changed on resume")
                if (
                    json.loads(
                        (Path(saved["run_dir"]) / "metrics.json").read_text(encoding="utf-8")
                    )
                    != saved
                ):
                    raise ValueError("Completed evaluation changed")
                continue
            job_folder = folder / f"seed_{fit['seed']}" / stamp
            job_folder.mkdir(parents=True, exist_ok=False)
            result = _job(root, job_folder, "evaluate", evaluation, 20 * 60)
            state["evaluations"].append(result)
            state.update(updated_utc=datetime.now(timezone.utc).isoformat())
            _save(state_path, state)
        for module in ("asg.eval.plots", "asg.eval.tables"):
            subprocess.run([sys.executable, "-m", module], cwd=root, check=True, timeout=900)
        state.update(
            status="evaluations_completed_acceptance_pending",
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        _save(state_path, state)
        print(f"Reduced E1 evaluations complete: {state_path}", flush=True)
        return 0
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        _save(state_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
