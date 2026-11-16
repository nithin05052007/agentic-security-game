"""Logged held-out detector evaluation from a completed fit (SPEC §§4, 10).

This is a single-model evaluation, not completion of the E1 model/seed matrix.
Size-stratified and source-stratified AP remain explicitly unmeasured.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import re
import shutil
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from asg.data.birdsai import CLASS_NAMES
from asg.perception.detector import evaluate_detector
from asg.perception.training import (
    _git_state,
    _hash_file,
    _project_path,
    _snapshot_dataset,
    _verify_inputs,
    _write_json,
    prepare_training,
)
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger
from asg.utils.provenance import (
    save_source_snapshot,
    source_hash,
    source_manifest,
    verify_source_snapshot,
)
from asg.utils.seed import set_seed

logger = get_logger(__name__)


def prepare_evaluation(config: Mapping[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Validate a saved training run and its original inputs without loading a model.

    Implements SPEC §§4, 10. Only completed, unchanged training artifacts from the
    current runner qualify; old untracked weights cannot acquire test independence.

    Args:
        config: Resolved configs/detector_eval.yaml values.
        root: Project/runtime root, discovered when omitted.

    Returns:
        Fingerprinted plan, including genuine revision provenance and blockers.
    """
    import hashlib

    root = (root or get_repo_root()).resolve()
    cfg = dict(config)
    provenance_mode = cfg.pop("provenance_mode", "git")
    if provenance_mode not in {"git", "source_snapshot"}:
        raise ValueError("provenance_mode must be git or source_snapshot")
    if set(cfg) != {"training_run", "output_root", "seed", "max_minutes", "execute", "options"}:
        raise ValueError("Supply exactly the fields in configs/detector_eval.yaml")
    cfg["provenance_mode"] = provenance_mode
    if type(cfg["execute"]) is not bool:
        raise ValueError("execute must be a boolean")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    minutes = cfg["max_minutes"]
    if type(minutes) not in (int, float) or not math.isfinite(minutes) or not 0 < minutes <= 30:
        raise ValueError("This evaluator supports a cooperative budget of at most 30 minutes")
    options = cfg["options"]
    required = {"imgsz", "device", "conf", "iou", "batch", "workers", "half", "plots", "max_det"}
    if not isinstance(options, dict) or set(options) != required:
        raise ValueError("Supply exactly the explicit evaluation options in detector_eval.yaml")
    for key in ("imgsz", "batch", "max_det"):
        if type(options[key]) is not int or options[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(options["workers"]) is not int or options["workers"] < 0:
        raise ValueError("workers must be a nonnegative integer")
    for key in ("half", "plots"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("conf", "iou"):
        value = options[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{key} must be finite in (0, 1]")
    if not isinstance(options["device"], str) or not re.fullmatch(
        r"cpu|(?:cuda:)?[0-9]+", options["device"]
    ):
        raise ValueError("device must be cpu or one explicit CUDA device")
    output = _project_path(root, cfg["output_root"])
    if output == root / "results" or not output.is_relative_to(root / "results"):
        raise ValueError("output_root must name an experiment directory under results/")
    source = _project_path(root, cfg["training_run"])
    if not source.is_relative_to(root / "results"):
        raise ValueError("training_run must name a saved run under results/")
    stored = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("status") != "completed":
        raise ValueError("Evaluation requires a completed fit, not a partial or failed run")
    training_plan = prepare_training(stored["requested_config"], root)
    # Evaluation code may legitimately have advanced since the fit. Verify the
    # archived training source, while recomputing data/config inputs with today's
    # resolver; never substitute today's source hash for the training artifact.
    expected_training_hash = training_plan["config_hash"]
    archived_source_hash = None
    if training_plan["provenance_mode"] == "source_snapshot":
        archived_source_hash = stored["logical_config"]["source_hash"]
        logical_training = dict(training_plan["logical_config"], source_hash=archived_source_hash)
        expected_training_hash = hashlib.sha256(
            json.dumps(logical_training, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    if (
        metrics.get("config_hash") != expected_training_hash
        or stored.get("config_hash") != expected_training_hash
    ):
        raise ValueError("Training configuration or original input fingerprints changed")
    training_sha = (source / "git_sha.txt").read_text(encoding="utf-8").strip()
    if (
        not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", training_sha)
        or metrics.get("git_sha") != training_sha
    ) and training_plan["provenance_mode"] == "git":
        raise ValueError("Training revision provenance is missing or inconsistent")
    if training_plan["provenance_mode"] == "source_snapshot":
        verify_source_snapshot(source, cast(str, archived_source_hash))
        if metrics.get("source_hash") != archived_source_hash:
            raise ValueError("Training source hash is missing or inconsistent")
        training_sha = metrics.get("git_sha")
    weights = _project_path(root, metrics["best_checkpoint"])
    if not weights.is_relative_to(source) or not weights.is_file():
        raise ValueError("Best checkpoint must be inside the selected training run")
    if _hash_file(weights) != metrics.get("best_checkpoint_sha256"):
        raise ValueError("Best checkpoint changed since training")
    source_hashes = {
        path.relative_to(root).as_posix(): _hash_file(path)
        for path in (
            source / "config.yaml",
            source / "metrics.json",
            source / "git_sha.txt",
            weights,
        )
    }
    logical = {key: value for key, value in cfg.items() if key not in {"execute", "output_root"}}
    logical.update(
        training_config_hash=expected_training_hash,
        training_git_sha=training_sha,
        source_artifact_hashes=source_hashes,
    )
    snapshot = source_manifest(root) if provenance_mode == "source_snapshot" else None
    if snapshot is not None:
        logical["source_hash"] = source_hash(snapshot)
    config_hash = hashlib.sha256(
        json.dumps(logical, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    sha, blocker = _git_state(root)
    return {
        "status": "planned",
        "config": cfg,
        "config_hash": config_hash,
        "logical_config": logical,
        "git_sha": sha,
        "source_hash": source_hash(snapshot) if snapshot is not None else None,
        "source_manifest": snapshot,
        "execution_blockers": [blocker] if blocker and provenance_mode == "git" else [],
        "training_plan": training_plan,
        "weights": str(weights),
        "scope": "One held-out test evaluation; E1 matrix remains incomplete",
    }


def run_evaluation(config: Mapping[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Execute a fingerprinted single-fit test evaluation, per SPEC §§4, 10.

    Args:
        config: Explicit evaluation settings, with execute=false for preparation.
        root: Project/runtime root, discovered when omitted.

    Returns:
        A plan or logged measurements. Failed executions persist their failure.
    """
    root = (root or get_repo_root()).resolve()
    plan = prepare_evaluation(config, root)
    cfg = plan["config"]
    if not cfg["execute"]:
        logger.info("Evaluation prepared; blockers: %s", plan["execution_blockers"])
        return plan
    if plan["execution_blockers"]:
        raise RuntimeError("; ".join(plan["execution_blockers"]))
    if cfg["options"]["device"] != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the requested evaluation device")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = _project_path(root, cfg["output_root"]) / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    (run_dir / "git_sha.txt").write_text(
        (plan["git_sha"] or "UNAVAILABLE: Git setup deferred by the human") + "\n", encoding="utf-8"
    )
    versions = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    )
    (run_dir / "env.txt").write_text(
        "\n".join(
            [
                f"python={platform.python_version()}",
                f"platform={platform.platform()}",
                f"torch_cuda_build={torch.version.cuda}",
            ]
            + versions
        )
        + "\n",
        encoding="utf-8",
    )
    result = {
        "status": "started",
        "run_dir": str(run_dir),
        "seed": cfg["seed"],
        "config_hash": plan["config_hash"],
        "git_sha": plan["git_sha"],
        "scope": plan["scope"],
        "source_hash": plan["source_hash"],
        "provenance_mode": cfg["provenance_mode"],
    }
    _write_json(run_dir / "metrics.json", result)
    try:
        if plan["source_manifest"] is not None:
            save_source_snapshot(root, run_dir, plan["source_manifest"])
        set_seed(cfg["seed"])
        copied = _snapshot_dataset(plan["training_plan"], root, run_dir)
        weights = run_dir / "checkpoint.pt"
        shutil.copyfile(plan["weights"], weights)
        expected_weight = plan["logical_config"]["source_artifact_hashes"][
            Path(plan["weights"]).relative_to(root).as_posix()
        ]
        if _hash_file(weights) != expected_weight:
            raise RuntimeError("Checkpoint changed while copying")
        copied[weights.relative_to(run_dir).as_posix()] = expected_weight
        _write_json(run_dir / "snapshot_fingerprints.json", copied)
        deadline = time.monotonic() + cfg["max_minutes"] * 60

        def check_deadline(_validator: Any) -> None:
            if time.monotonic() >= deadline:
                raise TimeoutError("Evaluation exceeded its cooperative time budget")

        options = dict(cfg["options"])
        main_options = {key: options.pop(key) for key in ("imgsz", "device", "conf", "iou")}
        measured = evaluate_detector(
            weights,
            run_dir / "dataset/data.yaml",
            split="test",
            **main_options,
            options={**options, "seed": cfg["seed"], "deterministic": True, "save_json": False},
            output_dir=run_dir / "evaluation",
            on_batch_end=check_deadline,
            expected_names=list(CLASS_NAMES.values()),
            coco_metrics=True,
        )
        check_deadline(None)
        _verify_inputs(plan["training_plan"], root)
        for relative, expected in {**plan["logical_config"]["source_artifact_hashes"]}.items():
            if _hash_file(root / relative) != expected:
                raise RuntimeError(f"Training artifact changed: {relative}")
        for relative, expected in copied.items():
            if _hash_file(run_dir / relative) != expected:
                raise RuntimeError(f"Evaluation snapshot changed: {relative}")
        sha, blocker = _git_state(root)
        if cfg["provenance_mode"] == "git" and (blocker or sha != plan["git_sha"]):
            raise RuntimeError("Git revision or source working tree changed during evaluation")
        if (
            plan["source_hash"] is not None
            and source_hash(source_manifest(root)) != plan["source_hash"]
        ):
            raise RuntimeError("Source code or configuration changed during evaluation")
        result.update(
            status="completed",
            evaluation=measured,
            unmeasured=[
                "E1 model/seed/resolution comparisons",
            ],
            limitations=[
                "Test separation does not audit initial pretraining data overlap",
                "Subset curation and initial pretraining overlap require separate review",
            ],
        )
        counts = measured.get("per_class_ground_truth_count", {})
        unsupported = [name for name, count in counts.items() if count == 0]
        if unsupported:
            result["limitations"].append("No held-out annotations for: " + ", ".join(unsupported))
        if measured.get("coco_by_source", {}).get("synthetic", {}).get("image_count") == 0:
            result["limitations"].append("Synthetic-source AP has no supporting images")
        _write_json(run_dir / "metrics.json", result)
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        _write_json(run_dir / "metrics.json", result)
        raise
    return result


def main() -> None:
    """Expose a dry-run-first Hydra entry point for Phase 1 evaluation."""
    root = get_repo_root()

    @hydra.main(version_base=None, config_path=str(root / "configs"), config_name="detector_eval")
    def cli(cfg: DictConfig) -> None:
        resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        if not isinstance(resolved, dict):
            raise ValueError("Expected a mapping configuration")
        result = run_evaluation(cast(dict[str, Any], resolved), root)
        logger.info("Evaluation status: %s", result["status"])

    cli()


if __name__ == "__main__":
    main()
