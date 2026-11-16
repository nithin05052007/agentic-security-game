"""Explicit, provenance-checked detector training (SPEC §§4, 10; TASKS Phase 1)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from asg.data.birdsai import CLASS_NAMES
from asg.data.leakage_check import check_split_leakage
from asg.data.splits import load_split_image_paths
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger
from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest
from asg.utils.seed import set_seed

logger = get_logger(__name__)


class _TrainingBudget:
    """Cooperative deadline checked by SDK callbacks; never rewrites epoch count."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.deadline = clock() + seconds
        self.expired = False

    def __call__(self, trainer: Any) -> None:
        if self.clock() >= self.deadline:
            self.expired = True
            trainer.stop = True


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Configured paths must be nonempty strings")
    path = (root / Path(value).expanduser()).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Configured path must stay within the project root: {value}")
    return path


def _git_state(root: Path) -> tuple[str | None, str | None]:
    """Read local provenance without initializing or changing Git."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if head.returncode:
            return None, "A committed Git revision is required for training execution"
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = head.stdout.strip()
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha):
            return None, "Git did not return a valid commit identifier"
        if status.returncode or status.stdout.strip():
            return sha, "A clean Git working tree is required for training execution"
        return sha, None
    except (OSError, subprocess.TimeoutExpired):
        return None, "Git provenance could not be read; training execution is disabled"


def _validate_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "model_weights",
        "dataset_dir",
        "manifest",
        "output_root",
        "seed",
        "max_minutes",
        "options",
        "augmentation",
    }
    if missing := required - config.keys():
        raise ValueError(f"Missing training settings: {sorted(missing)}")
    if unknown := config.keys() - required - {"execute", "allow_long_run", "provenance_mode"}:
        raise ValueError(f"Unknown training settings: {sorted(unknown)}")
    cfg: dict[str, Any] = json.loads(json.dumps(dict(config), allow_nan=False))
    cfg.setdefault("provenance_mode", "git")
    if cfg["provenance_mode"] not in {"git", "source_snapshot"}:
        raise ValueError("provenance_mode must be git or source_snapshot")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    budget = cfg["max_minutes"]
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget <= 0
    ):
        raise ValueError("max_minutes must be a finite positive number")
    for flag in ("execute", "allow_long_run"):
        if type(cfg.get(flag, False)) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    options, augmentation = cfg["options"], cfg["augmentation"]
    if not isinstance(options, dict) or not isinstance(augmentation, dict):
        raise ValueError("options and augmentation must be mappings")
    for key in ("epochs", "imgsz", "batch", "workers", "device", "amp"):
        if key not in options:
            raise ValueError(f"Missing training option: {key}")
    for key in ("epochs", "imgsz", "batch", "workers"):
        if type(options[key]) is not int or options[key] < (0 if key == "workers" else 1):
            raise ValueError(f"Invalid integer training option: {key}")
    if type(options["device"]) is int and options["device"] >= 0:
        options["device"] = str(options["device"])
    if not isinstance(options["device"], str) or not options["device"].strip():
        raise ValueError("device must be an explicit nonempty string")
    if not re.fullmatch(r"(?:cpu|(?:cuda:)?[0-9]+)", options["device"]):
        raise ValueError("Training supports CPU or one explicitly selected CUDA device")
    if type(options["amp"]) is not bool:
        raise ValueError("amp must be an explicit boolean")
    reserved = {
        "data",
        "project",
        "name",
        "seed",
        "time",
        "exist_ok",
        "resume",
        "save",
        "val",
        "deterministic",
        "pretrained",
        "split",
        "single_cls",
        "classes",
        "task",
        "mode",
    }
    if invalid := reserved & (options.keys() | augmentation.keys()):
        raise ValueError(f"Training provenance controls cannot be overridden: {sorted(invalid)}")
    if overlap := options.keys() & augmentation.keys():
        raise ValueError(f"Duplicate option/augmentation keys: {sorted(overlap)}")
    return cfg


def prepare_training(config: Mapping[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Validate and fingerprint a training plan without constructing a detector.

    Implements SPEC §§4, 10. Research settings must be supplied explicitly.

    Args:
        config: Resolved training YAML values; see configs/training.yaml.
        root: Project/runtime root, discovered when omitted.

    Returns:
        Serializable plan, input fingerprints, and execution blockers.
    """
    root = (root or get_repo_root()).resolve()
    cfg = _validate_settings(config)
    weights = _project_path(root, cfg["model_weights"])
    if not weights.is_file():
        raise FileNotFoundError(f"Local initial checkpoint not found: {weights}")
    if weights.suffix.lower() != ".pt":
        raise ValueError("model_weights must name a local .pt checkpoint")
    manifest_path = _project_path(root, cfg["manifest"])
    dataset = _project_path(root, cfg["dataset_dir"])
    output_root = _project_path(root, cfg["output_root"])
    if output_root == root / "results" or not output_root.is_relative_to(root / "results"):
        raise ValueError("output_root must name an experiment directory under results/")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("assignment_unit") != "sequence_id":
        raise ValueError("Training requires a manifest with assignment_unit=sequence_id")
    splits = {
        split: load_split_image_paths(root, split, manifest_path=manifest_path, dataset_dir=dataset)
        for split in ("train", "val", "test")
    }
    if any(not paths for paths in splits.values()):
        raise ValueError("Training requires nonempty train, val, and test splits")
    check_split_leakage(manifest_path)
    hashes = {}
    for paths in splits.values():
        for image in paths:
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(
                    f"Missing label file; use an empty file for an annotated background frame: {label}"
                )
            for path in (image, label):
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Dataset symlinks must remain inside the project root")
                hashes[path.relative_to(root).as_posix()] = _hash_file(path)
    fingerprint = {
        "initial_checkpoint_sha256": _hash_file(weights),
        "manifest_sha256": _hash_file(manifest_path),
        "dataset_files": dict(sorted(hashes.items())),
    }
    snapshot = source_manifest(root) if cfg["provenance_mode"] == "source_snapshot" else None
    if snapshot == {}:
        raise ValueError("Source snapshot cannot be empty")
    logical = {
        key: value
        for key, value in cfg.items()
        if key not in {"execute", "allow_long_run", "output_root"}
    }
    logical["input_fingerprints"] = fingerprint
    if snapshot is not None:
        logical["source_hash"] = source_hash(snapshot)
    config_hash = hashlib.sha256(
        json.dumps(logical, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    sha, git_blocker = _git_state(root)
    blockers = [git_blocker] if git_blocker and cfg["provenance_mode"] == "git" else []
    if cfg["max_minutes"] > 30 and not cfg.get("allow_long_run", False):
        blockers.append("Runs over 30 minutes require explicit human approval (AGENTS.md rule 5)")
    return {
        "status": "planned",
        "config_hash": config_hash,
        "config": cfg,
        "logical_config": logical,
        "git_sha": sha,
        "source_manifest": snapshot,
        "source_hash": source_hash(snapshot) if snapshot is not None else None,
        "provenance_mode": cfg["provenance_mode"],
        "execution_blockers": blockers,
        "split_paths": {
            key: [str(path.resolve()) for path in paths] for key, paths in splits.items()
        },
        "split_counts": {key: len(paths) for key, paths in splits.items()},
        "scope": "Training preparation; no accuracy result has been measured",
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _create_model(weights: Path) -> Any:
    # Keep detector construction and SDK initialization out of dry-run preparation.
    from ultralytics import YOLO  # type: ignore[attr-defined]

    return YOLO(str(weights))


def _verify_inputs(plan: dict[str, Any], root: Path) -> None:
    cfg = plan["config"]
    fingerprint = plan["logical_config"]["input_fingerprints"]
    files = dict(fingerprint["dataset_files"])
    files[cfg["model_weights"]] = fingerprint["initial_checkpoint_sha256"]
    files[cfg["manifest"]] = fingerprint["manifest_sha256"]
    for relative, expected in files.items():
        if _hash_file(_project_path(root, relative)) != expected:
            raise RuntimeError(f"Training input changed: {relative}")


def _snapshot_dataset(plan: dict[str, Any], root: Path, run_dir: Path) -> dict[str, str]:
    snapshot = run_dir / "dataset"
    expected = plan["logical_config"]["input_fingerprints"]["dataset_files"]
    copied = {}
    for split, paths in plan["split_paths"].items():
        lines = []
        for path_string in paths:
            image = Path(path_string)
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            for source, kind in ((image, "images"), (label, "labels")):
                target = snapshot / split / kind / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                digest = expected[source.relative_to(root).as_posix()]
                if _hash_file(target) != digest:
                    raise RuntimeError(f"Input changed while copying: {source}")
                copied[target.relative_to(run_dir).as_posix()] = digest
            lines.append(str(snapshot / split / "images" / image.name))
        (snapshot / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (snapshot / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(snapshot),
                "train": "train.txt",
                "val": "val.txt",
                "test": "test.txt",
                "names": CLASS_NAMES,
            }
        ),
        encoding="utf-8",
    )
    return copied


def run_training(config: Mapping[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Prepare or execute one logged detector fit, per SPEC §§4, 10.

    Args:
        config: Explicit training settings. execute defaults to false.
        root: Project/runtime root, discovered when omitted.

    Returns:
        A dry-run plan or completed run metadata; failed executions raise.
    """
    root = (root or get_repo_root()).resolve()
    plan = prepare_training(config, root)
    cfg = plan["config"]
    if not cfg.get("execute", False):
        logger.info("Training plan (no execution): %s", json.dumps(plan, sort_keys=True))
        return plan
    if plan["execution_blockers"]:
        raise RuntimeError("; ".join(plan["execution_blockers"]))
    if cfg["options"]["device"] != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the requested training device")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = _project_path(root, cfg["output_root"]) / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    dataset_yaml = run_dir / "dataset" / "data.yaml"
    checkpoint_snapshot = run_dir / "initial" / Path(cfg["model_weights"]).name
    kwargs = {
        **cfg["options"],
        **cfg["augmentation"],
        "data": str(dataset_yaml),
        "project": str(run_dir),
        # "model" is a reserved SDK sentinel replaced by the checkpoint stem.
        "name": "fit",
        "seed": cfg["seed"],
        # The SDK's time option changes its epoch target. Preserve the requested
        # schedule and use cooperative callbacks for the outer time budget.
        "time": None,
        "resume": False,
        "exist_ok": False,
        "save": True,
        "val": True,
        "split": "val",
        "single_cls": False,
        "classes": None,
        "deterministic": True,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "config_hash": plan["config_hash"],
                "logical_config": plan["logical_config"],
                "requested_config": cfg,
                "resolved_training_kwargs": kwargs,
                "initial_checkpoint_snapshot": str(checkpoint_snapshot),
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "git_sha.txt").write_text(
        (plan["git_sha"] or "UNAVAILABLE: Git setup deferred by the human") + "\n", encoding="utf-8"
    )
    versions = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    )
    environment = [
        f"python={platform.python_version()}",
        f"platform={platform.platform()}",
        f"torch_cuda_build={torch.version.cuda}",
    ]
    (run_dir / "env.txt").write_text("\n".join(environment + versions) + "\n", encoding="utf-8")
    _write_json(run_dir / "input_fingerprints.json", plan["logical_config"]["input_fingerprints"])
    result = {
        "status": "started",
        "seed": cfg["seed"],
        "config_hash": plan["config_hash"],
        "git_sha": plan["git_sha"],
        "source_hash": plan["source_hash"],
        "provenance_mode": plan["provenance_mode"],
        "run_dir": str(run_dir),
    }
    _write_json(run_dir / "metrics.json", result)
    try:
        if plan["source_manifest"] is not None:
            save_source_snapshot(root, run_dir, plan["source_manifest"])
        set_seed(cfg["seed"])
        _verify_inputs(plan, root)
        budget = _TrainingBudget(cfg["max_minutes"] * 60.0)
        copied = _snapshot_dataset(plan, root, run_dir)
        checkpoint_snapshot.parent.mkdir()
        shutil.copyfile(_project_path(root, cfg["model_weights"]), checkpoint_snapshot)
        if (
            _hash_file(checkpoint_snapshot)
            != plan["logical_config"]["input_fingerprints"]["initial_checkpoint_sha256"]
        ):
            raise RuntimeError("Initial checkpoint changed while copying")
        copied[checkpoint_snapshot.relative_to(run_dir).as_posix()] = _hash_file(
            checkpoint_snapshot
        )
        _write_json(run_dir / "snapshot_fingerprints.json", copied)
        model = _create_model(checkpoint_snapshot)
        if model.task != "detect":
            raise ValueError("Initial checkpoint must be an object detection model")
        model.add_callback("on_train_batch_end", budget)
        model.add_callback("on_train_epoch_end", budget)
        metrics = model.train(**kwargs)
        budget(model.trainer)
        trainer_args = json.loads(json.dumps(vars(model.trainer.args), default=str))
        (run_dir / "trainer_args.yaml").write_text(yaml.safe_dump(trainer_args), encoding="utf-8")
        drift = {
            key: {"requested": cfg["options"][key], "actual": trainer_args.get(key)}
            for key in ("epochs", "batch", "imgsz")
            if trainer_args.get(key) != cfg["options"][key]
        }
        if drift:
            result["configuration_drift"] = drift
            raise RuntimeError("Trainer changed the requested epochs, batch size, or image size")
        best = Path(model.trainer.best).resolve()
        if not best.is_file() or not best.resolve().is_relative_to(run_dir):
            raise RuntimeError("Trainer did not save a best checkpoint inside the run directory")
        values = getattr(metrics, "results_dict", {}) if metrics is not None else {}
        measured = {
            str(key): float(value) if math.isfinite(float(value)) else None
            for key, value in values.items()
        }
        _verify_inputs(plan, root)
        for relative, digest in copied.items():
            if _hash_file(run_dir / relative) != digest:
                raise RuntimeError(f"Training snapshot changed: {relative}")
        final_sha, git_blocker = _git_state(root)
        if cfg["provenance_mode"] == "git" and (git_blocker or final_sha != plan["git_sha"]):
            raise RuntimeError("Git revision or source working tree changed during training")
        if (
            plan["source_hash"] is not None
            and source_hash(source_manifest(root)) != plan["source_hash"]
        ):
            raise RuntimeError("Source code or configuration changed during training")
        result.update(
            {
                "status": "time_budget_reached" if budget.expired else "completed",
                "budget_exhausted": budget.expired,
                "training_device": str(model.trainer.device)
                if getattr(model.trainer, "device", None) is not None
                else None,
                "effective_amp": bool(model.trainer.amp)
                if getattr(model.trainer, "amp", None) is not None
                else None,
                "epochs_requested": cfg["options"]["epochs"],
                "last_epoch_index": model.trainer.epoch
                if isinstance(getattr(model.trainer, "epoch", None), int)
                else None,
                "validation_metrics": measured,
                "best_checkpoint": str(best),
                "best_checkpoint_sha256": _hash_file(best),
            }
        )
    except Exception as exc:
        result.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        _write_json(run_dir / "metrics.json", result)
        raise
    _write_json(run_dir / "metrics.json", result)
    logger.info("Training run saved to %s", run_dir)
    return result


def main() -> None:
    """Load Hydra training YAML and execute only when explicitly configured."""

    @hydra.main(
        version_base="1.3", config_path=str(get_repo_root() / "configs"), config_name="training"
    )
    def entrypoint(cfg: DictConfig) -> None:
        resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        if not isinstance(resolved, dict):
            raise ValueError("Training configuration must be a mapping")
        if not all(isinstance(key, str) for key in resolved):
            raise ValueError("Training configuration keys must be strings")
        run_training(cast(dict[str, Any], resolved))

    entrypoint()


if __name__ == "__main__":
    main()
