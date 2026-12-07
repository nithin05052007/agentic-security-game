"""Rebuild a bounded human-only detector pilot after loss of original weights.

This is a new narrow task, not recovery of the old five-class checkpoint. It uses
original whole-sequence assignments and reports the reused test set honestly.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import requests
import torch
import yaml
from ultralytics import YOLO

from asg.perception.training import _TrainingBudget

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(4)
    manifest = ROOT / "data/splits/manifest_official_v1.json"
    split = json.loads(manifest.read_text(encoding="utf-8"))
    original = ROOT / split["dataset_dir"]
    dataset = ROOT / "data/processed/human_recovery_v1"
    run = ROOT / "results/human-recovery-20261207"
    run.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "preparing",
        "seed": 20261207,
        "task": "Human-only detection; animals are background. Not comparable to prior five-class mAP.",
        "test_status": "Same historical whole-sequence split, already inspected in earlier development. Not untouched external validation.",
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "config": {
            "epochs": 3,
            "imgsz": 640,
            "batch": 8,
            "device": "cpu",
            "workers": 0,
            "optimizer": "AdamW",
            "lr0": 0.0002,
            "weight_decay": 0.0005,
            "freeze": 10,
            "amp": False,
            "plots": False,
            "cache": False,
            "max_minutes": 8,
            "training_selection": "Up to 60 human-positive frames per training sequence; up to 100 uniformly spaced negative training frames. Selection uses training labels only.",
        },
        "versions": {
            n: importlib.metadata.version(n)
            for n in ["ultralytics", "torch", "numpy", "opencv-python"]
        },
    }

    def save():
        (run / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    save()
    positives = {}
    negatives = []
    for name in split["train_images"]:
        text = (original / "train/labels" / Path(name).with_suffix(".txt")).read_text(
            encoding="utf-8"
        )
        if any(row.startswith("3 ") for row in text.splitlines()):
            positives.setdefault(name[:10], []).append(name)
        else:
            negatives.append(name)
    import numpy as np

    def sample(items, n):
        items = sorted(items)
        return (
            [items[i] for i in np.linspace(0, len(items) - 1, min(n, len(items)), dtype=int)]
            if items
            else []
        )

    train = sorted([x for v in positives.values() for x in sample(v, 60)] + sample(negatives, 100))
    selected = {"train": train, "val": split["val_images"], "test": split["test_images"]}
    record["split_counts"] = {k: len(v) for k, v in selected.items()}
    record["human_training_sequences"] = sorted(positives)
    for part, names in selected.items():
        images = dataset / "images" / part
        labels = dataset / "labels" / part
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for name in names:
            target = images / name
            source = original / "train/images" / name
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copyfile(source, target)
            source_label = original / "train/labels" / Path(name).with_suffix(".txt")
            rows = [
                "0 " + line.split(" ", 1)[1]
                for line in source_label.read_text(encoding="utf-8").splitlines()
                if line.startswith("3 ")
            ]
            (labels / Path(name).with_suffix(".txt")).write_text(
                "\n".join(rows) + "\n" if rows else "", encoding="utf-8"
            )
    (run / "selected_images.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    data_config = {
        "path": str(dataset),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "person"},
    }
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    weights = ROOT / "data/weights/initial/yolo26n.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
    if not weights.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if len(response.content) > 20_000_000:
            raise ValueError("Unexpected checkpoint size")
        weights.write_bytes(response.content)
    record["initial_weights"] = {
        "url": url,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "bytes": weights.stat().st_size,
    }
    record["status"] = "training"
    save()
    model = YOLO(str(weights))
    budget = _TrainingBudget(8 * 60)
    model.add_callback("on_train_batch_end", budget)
    model.add_callback("on_train_epoch_end", budget)
    options = {
        k: v for k, v in record["config"].items() if k not in ["max_minutes", "training_selection"]
    }
    started = time.perf_counter()
    model.train(
        data=str(data_yaml),
        project=str(run),
        name="fit",
        seed=record["seed"],
        deterministic=True,
        exist_ok=False,
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        fliplr=0.5,
        patience=3,
        **options,
    )
    record["training_seconds"] = time.perf_counter() - started
    record["budget_exhausted"] = budget.expired
    best = Path(model.trainer.best)
    if not best.exists():
        raise FileNotFoundError("No completed checkpoint available")
    record["best_weights_sha256"] = hashlib.sha256(best.read_bytes()).hexdigest()
    record["best_weights_path"] = str(best.relative_to(ROOT))
    record["status"] = "evaluating"
    save()
    # Checkpoint selected on validation by SDK. The test set is only read afterward.
    metrics = []
    for name, checkpoint in [("pretrained_person", weights), ("human_finetuned", best)]:
        evaluation = YOLO(str(checkpoint)).val(
            data=str(data_yaml),
            split="test",
            classes=[0],
            imgsz=640,
            batch=8,
            device="cpu",
            workers=0,
            plots=False,
            project=str(run),
            name=name,
            conf=0.001,
            verbose=False,
        )
        metrics.append(
            {
                "model": name,
                "map50": float(evaluation.box.map50),
                "map50_95": float(evaluation.box.map),
                "precision": float(evaluation.box.mp),
                "recall": float(evaluation.box.mr),
                "speed_ms": evaluation.speed,
            }
        )
    record["metrics"] = metrics
    record["status"] = (
        "completed_bounded_pilot" if not budget.expired else "time_budget_reached_pilot"
    )
    save()
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
