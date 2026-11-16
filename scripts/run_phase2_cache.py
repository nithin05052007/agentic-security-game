"""Cache the authorized Phase 2 real predictions; never train or refit on test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from asg.data.splits import load_split_image_paths
from asg.perception.calibration import collect_split_detections
from asg.perception.evaluation import prepare_evaluation
from asg.perception.training import _hash_file, _verify_inputs
from asg.utils.config import get_repo_root
from asg.utils.provenance import (
    save_source_snapshot,
    source_hash,
    source_manifest,
    verify_source_snapshot,
)
from asg.utils.seed import set_seed


def save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    """Collect deterministic, resumable image-level predictions with provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    root = get_repo_root().resolve()
    cfg = yaml.safe_load((root / "configs/phase2_cache.yaml").read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("Authorized Phase 2 prediction cache requires CUDA")
    selection_path = root / cfg["selection"]
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    verify_source_snapshot(selection_path.parent, selection["source_hash"])
    checkpoints = [Path(path).resolve() for path in selection["ensemble_checkpoints"]]
    representative = Path(selection["representative_checkpoint"]).resolve()
    if len(checkpoints) != 3 or representative not in checkpoints:
        raise ValueError("Expected the approved three-member ensemble")
    plans = []
    for checkpoint in checkpoints:
        if not checkpoint.is_relative_to(root / "results/E1_training"):
            raise ValueError("Checkpoint must stay inside saved Phase 1 training results")
        training_run = checkpoint.parents[2]
        metrics = json.loads((training_run / "metrics.json").read_text(encoding="utf-8"))
        plan = prepare_evaluation(
            {
                "training_run": training_run.relative_to(root).as_posix(),
                "output_root": "results/E2_cache",
                "seed": metrics["seed"],
                "max_minutes": 30,
                "execute": False,
                "provenance_mode": "source_snapshot",
                "options": {
                    "imgsz": cfg["imgsz"],
                    "device": cfg["device"],
                    "conf": cfg["conf"],
                    "iou": cfg["iou"],
                    "max_det": cfg["max_det"],
                    "batch": 1,
                    "workers": 0,
                    "half": False,
                    "plots": False,
                },
            },
            root,
        )
        if Path(plan["weights"]) != checkpoint:
            raise ValueError("Selection checkpoint does not match its training record")
        plans.append((metrics["seed"], checkpoint, plan))
    profile = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    snapshot = source_manifest(root)
    logical = {
        **cfg,
        "selection_sha256": _hash_file(selection_path),
        "checkpoint_hashes": {
            str(path.relative_to(root)): _hash_file(path) for path in checkpoints
        },
        "manifest_sha256": _hash_file(root / profile["manifest"]),
        "source_hash": source_hash(snapshot),
    }
    digest = hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = (root / args.resume).resolve() if args.resume else root / cfg["output_root"] / stamp
    if not folder.is_relative_to(root / "results/E2_cache"):
        raise ValueError("Cache output must stay in results/E2_cache")
    folder.mkdir(parents=True, exist_ok=bool(args.resume))
    state_path = folder / "metrics.json"
    if args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["config_hash"] != digest:
            raise ValueError("Cache configuration/source/input changed; do not silently resume")
        verify_source_snapshot(folder, logical["source_hash"])
    else:
        state = {
            "status": "started",
            "seed": cfg["seed"],
            "config_hash": digest,
            "git_sha": None,
            "provenance_mode": "source_snapshot",
            "source_hash": logical["source_hash"],
            "cells": {},
            "scope": "Phase 2 raw prediction cache only; no fitted calibration or simulator table yet",
        }
        (folder / "config.yaml").write_text(yaml.safe_dump(logical), encoding="utf-8")
        (folder / "git_sha.txt").write_text(
            "UNAVAILABLE: Git deferred by human\n", encoding="utf-8"
        )
        # Environment is the same verified runtime as the held-out evaluations.
        import importlib.metadata
        import platform

        (folder / "env.txt").write_text(
            f"python={platform.python_version()}\ntorch={torch.__version__}\ncuda={torch.version.cuda}\n"
            + "\n".join(
                sorted(
                    f"{dist.metadata['Name']}=={dist.version}"
                    for dist in importlib.metadata.distributions()
                    if dist.metadata["Name"]
                )
            )
            + "\n",
            encoding="utf-8",
        )
        save_source_snapshot(root, folder, snapshot)
    save(state_path, state)
    for variable in ("YOLO_CONFIG_DIR", "CUDA_CACHE_PATH", "MPLCONFIGDIR", "TORCH_HOME"):
        cache = folder / "cache" / variable.lower()
        (cache / "Ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache)
    os.environ.update(YOLO_OFFLINE="true", WANDB_MODE="disabled", MPLBACKEND="Agg")
    from ultralytics import YOLO

    try:
        for seed, checkpoint, plan in plans:
            set_seed(cfg["seed"])
            model = YOLO(str(checkpoint))
            sigmas = cfg["noise_levels"] if checkpoint == representative else [0.0]
            for split in ("val", "test"):
                paths = load_split_image_paths(root, split)
                for sigma in sigmas:
                    key = f"seed_{seed}_{split}_sigma_{sigma:.1f}"
                    cell = folder / key
                    cell.mkdir(exist_ok=True)
                    hashes = state["cells"].setdefault(key, {})
                    for index, path in enumerate(paths):
                        target = cell / f"{index:04d}.json"
                        if target.name in hashes:
                            if _hash_file(target) != hashes[target.name]:
                                raise ValueError("Saved completed frame cache changed")
                            continue
                        label_path = path.parent.parent / "labels" / f"{path.stem}.txt"
                        noise_identity = f"{cfg['seed']}:{split}:{sigma}:{path.name}"
                        noise_seed = int.from_bytes(
                            hashlib.sha256(noise_identity.encode()).digest()[:4], "little"
                        )
                        data = collect_split_detections(
                            model,
                            [path],
                            iou_threshold=0.5,
                            noise_sigma=sigma,
                            rng=set_seed(noise_seed),
                            record_frames=True,
                            options={
                                "conf": cfg["conf"],
                                "iou": cfg["iou"],
                                "imgsz": cfg["imgsz"],
                                "device": cfg["device"],
                                "max_det": cfg["max_det"],
                                "verbose": False,
                            },
                        )
                        frame = data["frames"][0]
                        frame.update(
                            image_sha256=_hash_file(path),
                            label_sha256=_hash_file(label_path),
                            noise_seed=noise_seed,
                            split=split,
                            sigma=sigma,
                            training_seed=seed,
                        )
                        save(target, frame)
                        hashes[target.name] = _hash_file(target)
                        state.update(
                            current_cell=key,
                            completed_frames=index + 1,
                            updated_utc=datetime.now(timezone.utc).isoformat(),
                        )
                        save(state_path, state)
                    print(f"Completed {key}: {len(paths)} frames", flush=True)
            _verify_inputs(plan["training_plan"], root)
            if (
                _hash_file(checkpoint)
                != logical["checkpoint_hashes"][str(checkpoint.relative_to(root))]
            ):
                raise ValueError("Checkpoint changed during collection")
            del model
        if source_hash(source_manifest(root)) != logical["source_hash"]:
            raise ValueError("Source changed during Phase 2 cache collection")
        state.update(status="completed", updated_utc=datetime.now(timezone.utc).isoformat())
        save(state_path, state)
        print(f"Raw prediction cache complete: {folder}", flush=True)
        return 0
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save(state_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
