"""Reduced-scope statistics and primary data CLI regressions."""

import pytest
import yaml

from asg.eval.phase1_summary import summarize_values


def test_seed_summary_preserves_missing_class_and_seed_scope():
    result = summarize_values([0.1, 0.2, 0.3], seed=17, samples=10000)
    assert result["mean"] == pytest.approx(0.2)
    assert result["sd"] == pytest.approx(0.1)
    assert result["ci95"][0] <= result["mean"] <= result["ci95"][1]
    assert result == summarize_values([0.1, 0.2, 0.3], seed=17, samples=10000)
    assert summarize_values([None, None, None], seed=17, samples=100)["mean"] is None
    with pytest.raises(ValueError):
        summarize_values([0.1, None, 0.3], seed=17, samples=100)
    with pytest.raises(ValueError):
        summarize_values([0.1, 0.2], seed=17, samples=100)


def test_data_cli_commands_use_primary_profile(tmp_path, monkeypatch):
    from asg.data import leakage_check, to_yolo
    from asg.utils import config

    profile = {"manifest": "data/splits/primary.json", "dataset_dir": "data/processed/primary"}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/data.yaml").write_text(yaml.safe_dump(profile))
    monkeypatch.setattr(config, "get_repo_root", lambda: tmp_path)
    monkeypatch.setattr(to_yolo, "get_repo_root", lambda: tmp_path)
    calls = []

    def check(path):
        calls.append(path)
        return {"train_count": 3, "val_count": 2, "test_count": 1}

    def export(path, output, **kwargs):
        calls.append((path, kwargs["dataset_dir"]))
        return {"yaml_path": "fixture", "counts": {"train": 3, "val": 2, "test": 1}}

    monkeypatch.setattr(leakage_check, "check_split_leakage", check)
    monkeypatch.setattr(to_yolo, "export_yolo_splits", export)
    with pytest.raises(SystemExit) as exit_info:
        leakage_check.main()
    assert exit_info.value.code == 0
    to_yolo.main()
    assert calls == [
        tmp_path / profile["manifest"],
        (tmp_path / profile["manifest"], tmp_path / profile["dataset_dir"]),
    ]
