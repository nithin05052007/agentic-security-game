"""Training contracts with synthetic files and stub trainers; no model is fitted."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from asg.perception import training


def _inputs(root: Path, *, labels: bool = True) -> dict:
    """Create an explicit synthetic fixture, not a research configuration."""
    weights = root / "initial.pt"
    weights.write_bytes(b"unit-test initial checkpoint, not real weights")
    split_dir = root / "data/splits"
    split_dir.mkdir(parents=True)
    manifest = {"version": "2.0", "assignment_unit": "sequence_id"}
    for sequence, split in enumerate(("train", "val", "test"), start=1):
        # Physical source folders are intentionally identical; only the manifest
        # defines the logical splits that the training backend must receive.
        image = root / f"dataset/train/images/{sequence:010d}_0000_0001.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f"synthetic fixture {split}".encode())
        if labels:
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("", encoding="utf-8")
        manifest[f"{split}_images"] = [image.name]
    (split_dir / "manifest_v1.json").write_text(json.dumps(manifest), encoding="utf-8")
    (split_dir / "train.txt").write_text("/stale-export/wrong.jpg\n", encoding="utf-8")
    return {
        "model_weights": "initial.pt",
        "dataset_dir": "dataset",
        "manifest": "data/splits/manifest_v1.json",
        "output_root": "results/fixture",
        "seed": 17,
        "max_minutes": 1,
        "execute": False,
        "allow_long_run": False,
        "options": {
            "epochs": 1,
            "imgsz": 32,
            "batch": 1,
            "device": "cpu",
            "workers": 0,
            "amp": False,
        },
        "augmentation": {"fliplr": 0.0},
    }


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict]:
    config = _inputs(tmp_path)
    # This commit ID exists only in the stubbed unit-test provenance provider.
    monkeypatch.setattr(training, "_git_state", lambda _: ("a" * 40, None))
    monkeypatch.setattr(training, "set_seed", Mock())
    return tmp_path, config


def _stub_trainer(monkeypatch, *, fail=False, save_best=True, change_input=None) -> Mock:
    def fit(**kwargs):
        run_dir = Path(kwargs["project"])
        for filename in ("config.yaml", "git_sha.txt", "env.txt", "input_fingerprints.json"):
            assert (run_dir / filename).is_file()
        assert json.loads((run_dir / "metrics.json").read_text())["status"] == "started"
        if fail:
            raise RuntimeError("unit-test forced trainer failure")
        best = run_dir / "fit/weights/best.pt"
        if save_best:
            best.parent.mkdir(parents=True)
            best.write_bytes(b"unit-test output checkpoint, not real weights")
        if change_input:
            change_input()
        model.trainer = SimpleNamespace(best=best, args=SimpleNamespace(**kwargs))
        return SimpleNamespace(results_dict={"fixture_validation_metric": float("nan")})

    model = Mock()
    model.task = "detect"
    model.train.side_effect = fit
    factory = Mock(return_value=model)
    monkeypatch.setattr(training, "_create_model", factory)
    return factory


def test_dry_run_uses_manifest_without_constructing_model(inputs, monkeypatch) -> None:
    root, cfg = inputs
    factory = Mock(side_effect=AssertionError("No detector may load during a dry run"))
    monkeypatch.setattr(training, "_create_model", factory)
    plan = training.run_training(cfg, root)
    assert plan["status"] == "planned"
    assert plan["split_counts"] == {"train": 1, "val": 1, "test": 1}
    assert Path(plan["split_paths"]["val"][0]).name.startswith("0000000002_")
    assert len(plan["config_hash"]) == 64
    assert not (root / "results").exists()
    factory.assert_not_called()


def test_output_name_is_not_sdk_model_sentinel(inputs, monkeypatch) -> None:
    """The installed SDK rewrites name='model' to the input checkpoint's stem."""
    from ultralytics.cfg import get_cfg

    root, cfg = inputs
    cfg["execute"] = True
    factory = _stub_trainer(monkeypatch)
    training.run_training(cfg, root)
    kwargs = factory.return_value.train.call_args.kwargs
    assert get_cfg(overrides={"name": kwargs["name"], "model": "different.pt"}).name == "fit"


def test_authorized_source_snapshot_runs_without_invented_git(inputs, monkeypatch) -> None:
    from asg.utils.provenance import verify_source_snapshot

    root, cfg = inputs
    source = root / "src/asg/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Unit-test source fixture\n")
    cfg.update(execute=True, provenance_mode="source_snapshot")
    monkeypatch.setattr(training, "_git_state", lambda _: (None, "Git intentionally pending"))
    _stub_trainer(monkeypatch)
    result = training.run_training(cfg, root)
    assert result["git_sha"] is None
    assert result["status"] == "completed"
    verify_source_snapshot(Path(result["run_dir"]), result["source_hash"])
    assert "UNAVAILABLE" in (Path(result["run_dir"]) / "git_sha.txt").read_text()


def test_source_change_invalidates_snapshot_fit(inputs, monkeypatch) -> None:
    root, cfg = inputs
    source = root / "src/asg/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Unit-test source fixture\n")
    cfg.update(execute=True, provenance_mode="source_snapshot")
    _stub_trainer(monkeypatch, change_input=lambda: source.write_text("# Changed fixture\n"))
    with pytest.raises(RuntimeError, match="Source code"):
        training.run_training(cfg, root)


def test_configuration_hash_is_repeatable_and_ignores_execution_controls(inputs) -> None:
    root, cfg = inputs
    first = training.prepare_training(cfg, root)
    changed = copy.deepcopy(cfg)
    changed.update(execute=True, output_root="results/another", allow_long_run=True)
    assert training.prepare_training(changed, root)["config_hash"] == first["config_hash"]
    changed["seed"] += 1
    assert training.prepare_training(changed, root)["config_hash"] != first["config_hash"]


@pytest.mark.parametrize("suffix", [".jpg", ".txt"])
def test_data_changes_change_configuration_fingerprint(inputs, suffix) -> None:
    root, cfg = inputs
    first = training.prepare_training(cfg, root)
    path = next((root / "dataset").rglob(f"*{suffix}"))
    path.write_bytes(b"changed synthetic fixture")
    assert training.prepare_training(cfg, root)["config_hash"] != first["config_hash"]


@pytest.mark.parametrize(
    "reason", ["A committed Git revision is required", "A clean Git working tree is required"]
)
def test_execution_is_blocked_by_missing_or_dirty_git(inputs, monkeypatch, reason) -> None:
    root, cfg = inputs
    cfg["execute"] = True
    monkeypatch.setattr(training, "_git_state", lambda _: (None, reason))
    factory = _stub_trainer(monkeypatch)
    with pytest.raises(RuntimeError, match="Git"):
        training.run_training(cfg, root)
    assert not (root / "results").exists()
    factory.assert_not_called()


def test_long_run_requires_explicit_approval(inputs, monkeypatch) -> None:
    root, cfg = inputs
    cfg.update(execute=True, max_minutes=60)
    factory = _stub_trainer(monkeypatch)
    with pytest.raises(RuntimeError, match="explicit human approval"):
        training.run_training(cfg, root)
    factory.assert_not_called()


def test_completed_stub_fit_records_provenance_and_frozen_split_lists(inputs, monkeypatch) -> None:
    root, cfg = inputs
    cfg["execute"] = True
    factory = _stub_trainer(monkeypatch)
    result = training.run_training(cfg, root)
    assert result["status"] == "completed"
    run_dir = Path(result["run_dir"])
    assert (run_dir / "git_sha.txt").read_text().strip() == "a" * 40
    persisted = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert persisted["config_hash"] == result["config_hash"]
    assert result["validation_metrics"]["fixture_validation_metric"] is None
    kwargs = factory.return_value.train.call_args.kwargs
    assert kwargs["seed"] == 17
    assert kwargs["time"] is None  # SDK timed mode must not rewrite the epoch schedule.
    assert kwargs["epochs"] == 1
    assert {call.args[0] for call in factory.return_value.add_callback.call_args_list} == {
        "on_train_batch_end",
        "on_train_epoch_end",
    }
    assert kwargs["resume"] is False
    assert kwargs["deterministic"] is True
    assert kwargs["split"] == "val" and kwargs["single_cls"] is False
    exported = yaml.safe_load(Path(kwargs["data"]).read_text())
    for split, sequence in (("train", 1), ("val", 2), ("test", 3)):
        names = (Path(exported["path"]) / exported[split]).read_text().splitlines()
        assert len(names) == 1 and Path(names[0]).name.startswith(f"{sequence:010d}_")
    assert (run_dir / "trainer_args.yaml").is_file()
    assert (run_dir / "initial/initial.pt").read_bytes() == (root / "initial.pt").read_bytes()
    assert factory.call_args.args[0] == run_dir / "initial/initial.pt"
    assert (run_dir / "snapshot_fingerprints.json").is_file()
    assert (run_dir / "env.txt").stat().st_size > 0
    training.set_seed.assert_called_once_with(17)


@pytest.mark.parametrize(
    "mode",
    ["backend_error", "missing_checkpoint", "changed_data", "changed_git", "changed_snapshot"],
)
def test_failed_execution_preserves_failed_status_and_provenance(inputs, monkeypatch, mode) -> None:
    root, cfg = inputs
    cfg["execute"] = True
    image = next((root / "dataset").rglob("*.jpg"))

    def change_snapshot():
        copied_image = next((root / "results/fixture").glob("*/dataset/train/images/*.jpg"))
        copied_image.write_bytes(b"SDK altered a snapshot fixture")

    _stub_trainer(
        monkeypatch,
        fail=mode == "backend_error",
        save_best=mode != "missing_checkpoint",
        change_input=(lambda: image.write_bytes(b"mutation during stub fit"))
        if mode == "changed_data"
        else change_snapshot
        if mode == "changed_snapshot"
        else None,
    )
    if mode == "changed_git":
        monkeypatch.setattr(
            training, "_git_state", Mock(side_effect=[("a" * 40, None), ("b" * 40, None)])
        )
    with pytest.raises(RuntimeError):
        training.run_training(cfg, root)
    runs = list((root / "results/fixture").iterdir())
    assert len(runs) == 1
    result = json.loads((runs[0] / "metrics.json").read_text())
    assert result["status"] == "failed"
    assert result["git_sha"] == "a" * 40
    assert "validation_metrics" not in result
    assert (runs[0] / "config.yaml").exists()


@pytest.mark.parametrize(
    "source, key",
    [("options", "data"), ("augmentation", "time"), ("options", "resume"), ("options", "split")],
)
def test_framework_controls_cannot_override_provenance(inputs, source, key) -> None:
    root, cfg = inputs
    cfg[source][key] = "override"
    with pytest.raises(ValueError, match="cannot be overridden"):
        training.prepare_training(cfg, root)


@pytest.mark.parametrize(
    "field, value",
    [
        ("seed", True),
        ("max_minutes", 0),
        ("execute", "yes"),
        ("output_root", "legacy/new-run"),
        ("output_root", "../outside"),
    ],
)
def test_invalid_settings_fail_before_any_execution(inputs, field, value) -> None:
    root, cfg = inputs
    cfg[field] = value
    with pytest.raises(ValueError):
        training.prepare_training(cfg, root)


def test_missing_labels_are_not_silently_treated_as_background(tmp_path) -> None:
    cfg = _inputs(tmp_path, labels=False)
    with pytest.raises(FileNotFoundError, match="Missing label file"):
        training.prepare_training(cfg, tmp_path)


def test_sequence_leakage_is_rejected(inputs) -> None:
    root, cfg = inputs
    manifest_path = root / cfg["manifest"]
    manifest = json.loads(manifest_path.read_text())
    manifest["val_images"] = manifest["train_images"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AssertionError, match="Leakage"):
        training.prepare_training(cfg, root)


def test_git_reader_uses_only_read_operations(tmp_path, monkeypatch) -> None:
    execute = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, "a" * 40 + "\n", ""),
            subprocess.CompletedProcess([], 0, " M src/asg/example.py\n", ""),
        ]
    )
    monkeypatch.setattr(training.subprocess, "run", execute)
    sha, blocker = training._git_state(tmp_path)
    assert sha == "a" * 40 and "clean Git" in blocker
    assert [call.args[0][1] for call in execute.call_args_list] == ["rev-parse", "status"]


def test_time_budget_requests_stop_without_changing_epoch_count() -> None:
    times = iter([100.0, 159.0, 160.0])
    budget = training._TrainingBudget(60, clock=lambda: next(times))
    trainer = SimpleNamespace(stop=False, args=SimpleNamespace(epochs=5))
    budget(trainer)
    assert trainer.stop is False
    budget(trainer)
    assert trainer.stop is True and budget.expired is True
    assert trainer.args.epochs == 5


def test_sdk_batch_size_adaptation_is_not_accepted_as_the_requested_protocol(
    inputs, monkeypatch
) -> None:
    root, cfg = inputs
    cfg["execute"] = True
    factory = _stub_trainer(monkeypatch)
    fit = factory.return_value.train.side_effect

    def adapted_fit(**kwargs):
        metrics = fit(**kwargs)
        factory.return_value.trainer.args.batch = 2
        return metrics

    factory.return_value.train.side_effect = adapted_fit
    with pytest.raises(RuntimeError, match="Trainer changed"):
        training.run_training(cfg, root)
    result = json.loads(next((root / "results/fixture").glob("*/metrics.json")).read_text())
    assert result["status"] == "failed"
    assert result["configuration_drift"]["batch"] == {"requested": 1, "actual": 2}


def test_expired_budget_is_reported_without_claiming_all_epochs_completed(
    inputs, monkeypatch
) -> None:
    root, cfg = inputs
    cfg["execute"] = True
    real_budget = training._TrainingBudget
    clock = iter([0.0, 61.0])
    monkeypatch.setattr(
        training, "_TrainingBudget", lambda seconds: real_budget(seconds, clock=lambda: next(clock))
    )
    _stub_trainer(monkeypatch)
    result = training.run_training(cfg, root)
    assert result["status"] == "time_budget_reached"
    assert result["budget_exhausted"] is True
    assert "epochs_completed" not in result


def test_leakage_checks_still_run_with_python_optimization(tmp_path) -> None:
    import sys

    manifest = tmp_path / "overlapping.json"
    manifest.write_text(
        json.dumps(
            {
                "train_images": ["0000000001_0000_0001.jpg"],
                "val_images": ["0000000001_0000_0002.jpg"],
                "test_images": [],
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            "from pathlib import Path; import sys; from asg.data.leakage_check import check_split_leakage; check_split_leakage(Path(sys.argv[1]))",
            str(manifest),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "Whole-sequence leakage" in result.stderr
