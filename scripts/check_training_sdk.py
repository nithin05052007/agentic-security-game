"""One bounded native fit on artificial rectangles; never a research benchmark.

Run with the selected project virtual environment. The parent enforces a ten-minute
process timeout; the worker requests one epoch with a two-minute cooperative budget.
No Git initialization, network access, BIRDSAI fitting, or accuracy claim is involved.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _worker(root: Path, run_dir: Path, weights: Path, device: str) -> None:
    import importlib.metadata
    import shutil

    import numpy as np
    import torch
    from PIL import Image

    from asg.data.birdsai import CLASS_NAMES
    from asg.perception.detector import evaluate_detector
    from asg.perception.training import (
        _create_model,
        _hash_file,
        _snapshot_dataset,
        _TrainingBudget,
        _verify_inputs,
        prepare_training,
    )

    scope = "Synthetic SDK integration check only; not BIRDSAI training or accuracy evidence"
    report: dict = {"scope": scope, "passed": False, "git_sha": None}
    try:
        fixture = run_dir / "fixture"
        manifest: dict = {"version": "2.0", "assignment_unit": "sequence_id"}
        rng = np.random.default_rng(17)
        for split, count in (("train", 10), ("val", 5), ("test", 5)):
            names = []
            for index in range(count):
                name = f"fixture{split}_0000_{index:04d}.jpg"
                image = fixture / "train/images" / name
                label = fixture / "train/labels" / f"{Path(name).stem}.txt"
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                pixels = rng.integers(0, 20, size=(64, 64, 3), dtype=np.uint8)
                pixels[16:48, 16:48] = 220
                Image.fromarray(pixels).save(image)
                label.write_text(f"{index % 5} 0.5 0.5 0.5 0.5\n", encoding="utf-8")
                names.append(name)
            manifest[f"{split}_images"] = names
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        options = {
            "epochs": 1,
            "imgsz": 64,
            "batch": 2,
            "device": device,
            "workers": 0,
            "amp": False,
        }
        config = {
            "model_weights": weights.relative_to(root).as_posix(),
            "dataset_dir": fixture.relative_to(root).as_posix(),
            "manifest": manifest_path.relative_to(root).as_posix(),
            "output_root": "results/synthetic_fixture_unused",
            "seed": 17,
            "max_minutes": 2,
            "execute": False,
            "options": options,
            "augmentation": {
                "mosaic": 0.0,
                "fliplr": 0.0,
                "hsv_h": 0.0,
                "hsv_s": 0.0,
                "hsv_v": 0.0,
                "scale": 0.0,
                "translate": 0.0,
            },
        }
        plan = prepare_training(config, root)
        report.update(
            config_hash=plan["config_hash"],
            git_sha=plan["git_sha"],
            research_execution_blockers=plan["execution_blockers"],
        )
        (run_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        snapshot_hashes = _snapshot_dataset(plan, root, run_dir)
        local_weights = run_dir / weights.name
        shutil.copyfile(weights, local_weights)
        report["initial_weights_sha256"] = _hash_file(weights)
        if _hash_file(local_weights) != report["initial_weights_sha256"]:
            raise RuntimeError("Initial checkpoint copy differs")
        model = _create_model(local_weights)
        before: dict = {}
        changes: list[int] = []

        def capture_initial(trainer):
            for name, parameter in trainer.model.named_parameters():
                if parameter.requires_grad:
                    before[name] = parameter.detach().cpu().clone()

        def check_update(trainer):
            changes.append(
                sum(
                    not torch.equal(before[name], parameter.detach().cpu())
                    for name, parameter in trainer.model.named_parameters()
                    if name in before
                )
            )

        budget = _TrainingBudget(120)
        model.add_callback("on_train_start", capture_initial)
        model.add_callback("on_train_epoch_end", check_update)
        model.add_callback("on_train_batch_end", budget)
        model.add_callback("on_train_epoch_end", budget)
        model.train(
            data=str(run_dir / "dataset/data.yaml"),
            project=str(run_dir),
            name="fit",
            **options,
            **config["augmentation"],
            seed=17,
            deterministic=True,
            time=None,
            resume=False,
            exist_ok=False,
            save=True,
            val=True,
            split="val",
            single_cls=False,
            classes=None,
            plots=False,
            cache=False,
            optimizer="SGD",
            warmup_epochs=0.0,
            nbs=2,
        )
        _verify_inputs(plan, root)
        for path, expected in snapshot_hashes.items():
            if _hash_file(run_dir / path) != expected:
                raise RuntimeError(f"Snapshot input changed: {path}")
        with (run_dir / "fit/results.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        losses = [
            float(value)
            for row in rows
            for key, value in row.items()
            if key.strip().startswith("train/") and key.strip().endswith("loss")
        ]
        best = Path(model.trainer.best)
        evaluation = evaluate_detector(
            best,
            run_dir / "dataset/data.yaml",
            split="test",
            imgsz=64,
            device=device,
            conf=0.001,
            iou=0.7,
            output_dir=run_dir / "evaluation",
            options={
                "plots": True,
                "batch": 2,
                "workers": 0,
                "half": False,
                "save_json": False,
                "max_det": 300,
                "seed": 17,
                "deterministic": True,
            },
            expected_names=list(CLASS_NAMES.values()),
            coco_metrics=True,
        )
        (run_dir / "synthetic-evaluation.json").write_text(
            json.dumps({"scope": scope, "evaluation": evaluation}, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        evaluation_passed = "confusion_matrix" in evaluation and evaluation[
            "per_class_ground_truth_count"
        ] == dict.fromkeys(CLASS_NAMES.values(), 1)
        effective = {key: getattr(model.trainer.args, key) for key in options}
        passed = (
            len(rows) == 1
            and bool(losses)
            and all(map(math.isfinite, losses))
            and bool(changes)
            and changes[-1] > 0
            and best.is_file()
            and all(effective[key] == value for key, value in options.items() if key != "device")
            and not budget.expired
            and evaluation_passed
        )
        report.update(
            passed=passed,
            finite_training_losses=bool(losses) and all(map(math.isfinite, losses)),
            changed_parameter_tensors=changes,
            checkpoint_saved=best.is_file(),
            checkpoint_sha256=_hash_file(best) if best.is_file() else None,
            epoch_rows=len(rows),
            effective_options=effective,
            training_device=str(model.trainer.device),
            budget_expired=budget.expired,
            synthetic_evaluation_serializable=True,
            synthetic_evaluation_checks_passed=evaluation_passed,
            versions={
                name: importlib.metadata.version(name)
                for name in ("torch", "torchvision", "ultralytics", "numpy")
            },
        )
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (run_dir / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError("Native SDK check did not meet its engineering checks")


def main() -> int:
    """Run a child with offline caches and a hard timeout, retaining its full log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("yolo26n.pt"))
    parser.add_argument("--device", choices=("cpu", "0"), default="cpu")
    parser.add_argument("--worker-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    weights = (root / args.weights).resolve()
    if not weights.is_relative_to(root) or not weights.is_file():
        parser.error("--weights must be an existing checkpoint inside this project")
    if args.worker_dir:
        run_dir = args.worker_dir.resolve()
        if not run_dir.is_relative_to(root / "outputs/verification/native-training"):
            parser.error("Worker directory must stay inside the native-training output folder")
        _worker(root, run_dir, weights, args.device)
        return 0
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = root / "outputs/verification/native-training" / timestamp
    run_dir.mkdir(parents=True)
    env = dict(os.environ, YOLO_OFFLINE="true", WANDB_MODE="disabled")
    for variable in (
        "YOLO_CONFIG_DIR",
        "CUDA_CACHE_PATH",
        "TORCH_HOME",
        "MPLCONFIGDIR",
        "TEMP",
        "TMP",
    ):
        directory = run_dir / "cache" / variable.lower()
        directory.mkdir(parents=True)
        env[variable] = str(directory)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--weights",
        str(weights),
        "--device",
        args.device,
        "--worker-dir",
        str(run_dir),
    ]
    try:
        with (run_dir / "worker.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600,
                check=False,
            )
        code = result.returncode
    except subprocess.TimeoutExpired:
        (run_dir / "timeout.json").write_text(
            json.dumps({"passed": False, "reason": "600-second hard timeout"}), encoding="utf-8"
        )
        code = 1
    print(f"Native synthetic training check exit={code}; logs: {run_dir}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
