"""Audit existing data and run one validation-gated detector recovery candidate.

This never downloads data, changes splits, or promises a target accuracy. Existing
models and test reports remain intact. No old matrix/coordinator is restarted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(config: dict[str, Any], output: Path) -> dict[str, Any]:
    """Measure class support, box scale and exact-image leakage on existing inputs."""
    from asg.data.splits import load_split_image_paths
    from asg.perception.training import prepare_training

    plan = prepare_training(config, ROOT)
    if plan["execution_blockers"]:
        raise RuntimeError(str(plan["execution_blockers"]))
    manifest = ROOT / config["manifest"]
    dataset = ROOT / config["dataset_dir"]
    hashes: dict[str, set[str]] = defaultdict(set)
    report: dict[str, Any] = {
        "splits": {},
        "source_hash": plan["source_hash"],
        "config_hash": plan["config_hash"],
        "git_sha": None,
    }
    for split in ("train", "val", "test"):
        paths = load_split_image_paths(ROOT, split, manifest_path=manifest, dataset_dir=dataset)
        counts: Counter[int] = Counter()
        widths, heights = [], []
        empty = 0
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].add(split)
            with Image.open(path) as image:
                width, height = image.size
            label = path.parent.parent / "labels" / f"{path.stem}.txt"
            lines = label.read_text(encoding="utf-8").splitlines()
            empty += not bool(lines)
            for line in lines:
                cls, cx, cy, bw, bh = map(float, line.split())
                if (
                    not all(np.isfinite([cls, cx, cy, bw, bh]))
                    or cls not in range(5)
                    or not 0 <= cx <= 1
                    or not 0 <= cy <= 1
                    or not 0 < bw <= 1
                    or not 0 < bh <= 1
                ):
                    raise ValueError(f"Invalid YOLO annotation: {label}")
                counts[int(cls)] += 1
                scale = 640 / max(width, height)
                widths.append(bw * width * scale)
                heights.append(bh * height * scale)
        report["splits"][split] = {
            "images": len(paths),
            "objects": sum(counts.values()),
            "class_counts": dict(counts),
            "background_images": empty,
            "median_box_width_at_640": float(np.median(widths)),
            "median_box_height_at_640": float(np.median(heights)),
            "objects_with_either_side_under_16px_at_640": sum(
                min(w, h) < 16 for w, h in zip(widths, heights, strict=True)
            ),
        }
    report["cross_split_exact_duplicate_images"] = sum(
        len(splits) > 1 for splits in hashes.values()
    )
    if report["cross_split_exact_duplicate_images"]:
        raise ValueError("Exact duplicate images cross the recorded split boundaries")
    old = ROOT / "results/E1_training/yolo26n_640/seed_17/20261025T111712721163Z"
    rows = list(csv.DictReader((old / "fit/results.csv").open(encoding="utf-8")))
    best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    report["baseline_validation_best_epoch"] = int(best["epoch"])
    report["baseline_validation_best_ap50_95"] = float(best["metrics/mAP50-95(B)"])
    report["baseline_training_epochs"] = len(rows)
    report["baseline_scope"] = (
        "Existing model stopped early; early validation peak suggests a training/generalization problem, not proof of its cause."
    )
    write(output / "audit.json", report)
    write(
        output / "preflight.json",
        {
            key: plan[key]
            for key in ("config_hash", "source_hash", "split_counts", "execution_blockers")
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", default="configs/detector_recovery.yaml")
    parser.add_argument(
        "--baseline-run", default="results/E1_training/yolo26n_640/seed_17/20261025T111712721163Z"
    )
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    ledger = ROOT / "outputs/detector-recovery" / stamp
    ledger.mkdir(parents=True, exist_ok=False)
    state: dict[str, Any] = {
        "status": "auditing",
        "ledger": str(ledger),
        "target_metric": "mAP50 on the existing held-out split",
        "target": 0.90,
        "target_is_guaranteed": False,
        "source_frozen_during_fit": True,
    }
    write(ledger / "state.json", state)
    try:
        report = audit(config, ledger)
        state.update(status="audited", audit=str(ledger / "audit.json"))
        write(ledger / "state.json", state)
        if not args.execute:
            print(json.dumps(state, indent=2))
            return
        import torch

        from asg.perception.evaluation import run_evaluation
        from asg.perception.training import run_training

        if not torch.cuda.is_available():
            raise RuntimeError("This recovery candidate requires the authorized CUDA environment")
        config["execute"] = True
        state.update(status="training", gpu=torch.cuda.get_device_name(0))
        write(ledger / "state.json", state)
        training = run_training(config, ROOT)
        state["training"] = training
        if training["status"] != "completed":
            state.update(
                status="training_budget_reached",
                next_action="Review partial candidate; do not relabel it completed or replace the baseline",
            )
            write(ledger / "state.json", state)
            return
        old_validation = json.loads(
            (ROOT / args.baseline_run / "metrics.json").read_text(encoding="utf-8")
        )["validation_metrics"]["metrics/mAP50-95(B)"]
        candidate = training["validation_metrics"]["metrics/mAP50-95(B)"]
        state.update(
            validation_selection={
                "baseline_ap50_95": old_validation,
                "candidate_ap50_95": candidate,
                "rule": "Evaluate candidate on test only if validation AP50:95 improves; original reports remain preserved",
            }
        )
        if candidate <= old_validation:
            state.update(
                status="candidate_not_selected",
                reason="Validation AP50:95 did not improve. No new test evaluation or default-model change.",
            )
        else:
            state["status"] = "evaluating_selected_candidate"
            write(ledger / "state.json", state)
            evaluation = run_evaluation(
                {
                    "training_run": Path(training["run_dir"]).relative_to(ROOT).as_posix(),
                    "output_root": "results/detector_recovery_evaluation",
                    "seed": config["seed"],
                    "max_minutes": 10,
                    "execute": True,
                    "provenance_mode": "source_snapshot",
                    "options": {
                        "imgsz": 960,
                        "device": "0",
                        "conf": 0.001,
                        "iou": 0.7,
                        "batch": 4,
                        "workers": 0,
                        "half": False,
                        "plots": True,
                        "max_det": 300,
                    },
                },
                ROOT,
            )
            state.update(
                status="evaluated",
                evaluation=evaluation,
                target_reached=evaluation["evaluation"]["metrics"]["mAP50"] >= 0.90,
                next_action="Inspect genuine held-out results and errors before any optional default-model update",
            )
        write(ledger / "state.json", state)
        print(
            json.dumps(
                {"status": state["status"], "ledger": str(ledger), "audit": report}, indent=2
            )
        )
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        write(ledger / "state.json", state)
        raise


if __name__ == "__main__":
    main()
