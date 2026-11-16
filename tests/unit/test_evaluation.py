"""Evaluation provenance contracts with fixture artifacts; no detector is fitted."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from asg.perception import evaluation, training


@pytest.fixture
def saved_fit(tmp_path, monkeypatch):
    """Create a stubbed research record solely to test artifact validation."""
    monkeypatch.setattr(training, "_git_state", lambda _: ("a" * 40, None))
    monkeypatch.setattr(evaluation, "_git_state", lambda _: ("b" * 40, None))
    monkeypatch.setattr(evaluation, "set_seed", Mock())
    initial = tmp_path / "initial.pt"
    initial.write_bytes(b"fixture, not a real checkpoint")
    manifest = {"version": "2.0", "assignment_unit": "sequence_id"}
    for index, split in enumerate(("train", "val", "test")):
        name = f"{index:010d}_0000_0001.jpg"
        image = tmp_path / "dataset/train/images" / name
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"fixture, not a real image")
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("", encoding="utf-8")
        manifest[f"{split}_images"] = [name]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "model_weights": "initial.pt",
        "dataset_dir": "dataset",
        "manifest": "manifest.json",
        "output_root": "results/training",
        "seed": 17,
        "max_minutes": 1,
        "execute": False,
        "options": {
            "epochs": 1,
            "imgsz": 64,
            "batch": 2,
            "workers": 0,
            "device": "cpu",
            "amp": False,
        },
        "augmentation": {},
    }
    plan = training.prepare_training(config, tmp_path)
    source = tmp_path / "results/training/stub"
    source.mkdir(parents=True)
    best = source / "best.pt"
    best.write_bytes(b"stub output checkpoint")
    (source / "config.yaml").write_text(
        yaml.safe_dump({"requested_config": config, "config_hash": plan["config_hash"]}),
        encoding="utf-8",
    )
    (source / "git_sha.txt").write_text("a" * 40, encoding="utf-8")
    (source / "metrics.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "config_hash": plan["config_hash"],
                "git_sha": "a" * 40,
                "best_checkpoint": str(best),
                "best_checkpoint_sha256": training._hash_file(best),
            }
        ),
        encoding="utf-8",
    )
    return tmp_path, {
        "training_run": "results/training/stub",
        "output_root": "results/E1",
        "seed": 17,
        "max_minutes": 1,
        "execute": False,
        "options": {
            "imgsz": 64,
            "device": "cpu",
            "conf": 0.001,
            "iou": 0.7,
            "batch": 2,
            "workers": 0,
            "half": False,
            "plots": True,
            "max_det": 300,
        },
    }


def test_preview_never_loads_detector(saved_fit, monkeypatch):
    root, cfg = saved_fit
    detector = Mock(side_effect=AssertionError("No model in preview"))
    monkeypatch.setattr(evaluation, "evaluate_detector", detector)
    plan = evaluation.run_evaluation(cfg, root)
    assert plan["status"] == "planned"
    assert plan["logical_config"]["training_git_sha"] == "a" * 40
    assert plan["git_sha"] == "b" * 40
    assert not (root / "results/E1").exists()
    detector.assert_not_called()


@pytest.mark.parametrize(
    "change", ["checkpoint", "image", "label", "config", "partial", "revision"]
)
def test_changed_or_incomplete_training_artifact_rejected(saved_fit, change):
    root, cfg = saved_fit
    source = root / cfg["training_run"]
    if change in {"checkpoint", "image", "label"}:
        path = {
            "checkpoint": source / "best.pt",
            "image": next((root / "dataset/train/images").glob("*.jpg")),
            "label": next((root / "dataset/train/labels").glob("*.txt")),
        }[change]
        path.write_bytes(b"changed fixture")
    elif change == "config":
        stored = yaml.safe_load((source / "config.yaml").read_text())
        stored["requested_config"]["options"]["imgsz"] = 96
        (source / "config.yaml").write_text(yaml.safe_dump(stored))
    elif change == "partial":
        metrics = json.loads((source / "metrics.json").read_text())
        metrics["status"] = "time_budget_reached"
        (source / "metrics.json").write_text(json.dumps(metrics))
    else:
        (source / "git_sha.txt").write_text("unknown")
    with pytest.raises(ValueError):
        evaluation.prepare_evaluation(cfg, root)


def test_execution_requires_current_clean_revision(saved_fit, monkeypatch):
    root, cfg = saved_fit
    cfg["execute"] = True
    monkeypatch.setattr(evaluation, "_git_state", lambda _: (None, "Git is pending"))
    with pytest.raises(RuntimeError, match="Git is pending"):
        evaluation.run_evaluation(cfg, root)
    assert not (root / "results/E1").exists()


def test_success_uses_snapshot_and_keeps_unmeasured_fields(saved_fit, monkeypatch):
    root, cfg = saved_fit
    cfg["execute"] = True

    def validate(weights, data, **kwargs):
        assert Path(weights).name == "checkpoint.pt"
        run = Path(data).parent.parent
        for name in ("config.yaml", "metrics.json", "git_sha.txt", "env.txt"):
            assert (run / name).is_file()
        assert kwargs["split"] == "test"
        assert kwargs["expected_names"] == ["dog", "elephant", "giraffe", "human", "lion"]
        return {"scope": "stubbed measurements, not real evaluation"}

    monkeypatch.setattr(evaluation, "evaluate_detector", validate)
    result = evaluation.run_evaluation(cfg, root)
    assert result["status"] == "completed"
    assert "E1 model/seed/resolution comparisons" in result["unmeasured"]


def test_failure_logged_without_completed_claim(saved_fit, monkeypatch):
    root, cfg = saved_fit
    cfg["execute"] = True
    monkeypatch.setattr(
        evaluation, "evaluate_detector", Mock(side_effect=RuntimeError("fixture failure"))
    )
    with pytest.raises(RuntimeError, match="fixture failure"):
        evaluation.run_evaluation(cfg, root)
    saved = next((root / "results/E1").glob("*/metrics.json"))
    assert json.loads(saved.read_text())["status"] == "failed"


def test_snapshot_provenance_validated_without_git(saved_fit, monkeypatch):
    from asg.utils.provenance import save_source_snapshot

    root, cfg = saved_fit
    source = root / "src/asg/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Unit-test source fixture\n")
    run = root / cfg["training_run"]
    stored = yaml.safe_load((run / "config.yaml").read_text())
    stored["requested_config"]["provenance_mode"] = "source_snapshot"
    plan = training.prepare_training(stored["requested_config"], root)
    stored["config_hash"] = plan["config_hash"]
    stored["logical_config"] = plan["logical_config"]
    (run / "config.yaml").write_text(yaml.safe_dump(stored))
    metrics = json.loads((run / "metrics.json").read_text())
    metrics.update(config_hash=plan["config_hash"], source_hash=plan["source_hash"], git_sha=None)
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "git_sha.txt").write_text("UNAVAILABLE: test fixture")
    save_source_snapshot(root, run, plan["source_manifest"])
    cfg.update(execute=True, provenance_mode="source_snapshot")
    monkeypatch.setattr(evaluation, "_git_state", lambda _: (None, "Git pending"))
    monkeypatch.setattr(evaluation, "evaluate_detector", lambda *args, **kwargs: {})
    result = evaluation.run_evaluation(cfg, root)
    assert result["git_sha"] is None
    assert result["source_hash"] == plan["source_hash"]
    assert result["status"] == "completed"
    source.write_text("# Updated evaluation source fixture\n")
    new_plan = evaluation.prepare_evaluation(cfg, root)
    assert new_plan["logical_config"]["training_config_hash"] == plan["config_hash"]
    assert new_plan["source_hash"] != plan["source_hash"]
    # A changed source archive cannot be accepted as a verified fit.
    (run / "source_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Source manifest"):
        evaluation.prepare_evaluation(cfg, root)


def test_snapshot_or_source_mutation_rejected(saved_fit, monkeypatch):
    root, cfg = saved_fit
    cfg["execute"] = True

    def mutate(weights, data, **kwargs):
        image = next((Path(data).parent / "test/images").glob("*.jpg"))
        image.write_bytes(b"changed by stub backend")
        return {}

    monkeypatch.setattr(evaluation, "evaluate_detector", mutate)
    with pytest.raises(RuntimeError, match="snapshot changed"):
        evaluation.run_evaluation(cfg, root)


@pytest.mark.parametrize(
    "key,value",
    [
        ("conf", 0),
        ("iou", float("nan")),
        ("batch", -1),
        ("device", "0,1"),
        ("half", "false"),
        ("workers", -1),
    ],
)
def test_invalid_options_rejected(saved_fit, key, value):
    root, original = saved_fit
    cfg = copy.deepcopy(original)
    cfg["options"][key] = value
    with pytest.raises(ValueError):
        evaluation.prepare_evaluation(cfg, root)
