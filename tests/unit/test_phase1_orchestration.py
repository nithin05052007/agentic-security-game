"""Validation selection and worker deadline regressions; no real fit is launched."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from asg.utils.provenance import source_manifest


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/run_phase1_matrix.py"
    spec = importlib.util.spec_from_file_location("phase1_matrix_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selection_uses_mean_validation_not_best_seed(tmp_path):
    module = _module()
    source = tmp_path / "src/asg/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Unit-test fixture\n")
    fits = []
    for size, scores in ((640, [0.99, 0.0, 0.0]), (960, [0.5, 0.5, 0.5])):
        for seed, score in zip((17, 29, 43), scores, strict=True):
            run = tmp_path / f"results/fixture/{size}_{seed}"
            run.mkdir(parents=True)
            (run / "metrics.json").write_text(json.dumps({"fixture_validation": score}))
            (run / "env.txt").write_text("Unit-test fixture")
            fits.append(
                {
                    "model": "fixture",
                    "imgsz": size,
                    "seed": seed,
                    "result": {
                        "run_dir": str(run),
                        "best_checkpoint": str(run / "stub.pt"),
                        "validation_metrics": {"metrics/mAP50-95(B)": score},
                    },
                }
            )
    selected = module._select(tmp_path, fits, source_manifest(tmp_path), "fixture")
    record = json.loads((selected / "metrics.json").read_text())
    assert record["selected_cell"]["imgsz"] == 960
    assert len(record["ensemble_checkpoints"]) == 3
    assert record["git_sha"] is None


def test_hard_timeout_marks_started_run_failed(tmp_path, monkeypatch):
    module = _module()
    folder = tmp_path / "outputs/phase1-matrix/fixture"
    folder.mkdir(parents=True)
    cfg = {"output_root": "results/fixture", "seed": 17}
    run = tmp_path / "results/fixture/stub"

    def timeout(*args, **kwargs):
        run.mkdir(parents=True)
        (run / "config.yaml").write_text(yaml.safe_dump({"requested_config": cfg}))
        (run / "metrics.json").write_text('{"status": "started"}')
        raise subprocess.TimeoutExpired("fixture worker", 1)

    monkeypatch.setattr(module.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        module._job(tmp_path, folder, "train", cfg, 1)
    assert json.loads((run / "metrics.json").read_text())["status"] == "failed"


@pytest.mark.parametrize(
    ("kind", "ledger", "accepted"),
    [
        ("evaluate", "phase1-reduced", True),
        ("train", "phase1-reduced", False),
        ("evaluate", "phase1-reduced-escape", False),
        ("train", "phase1-matrix", True),
    ],
)
def test_worker_reduced_ledger_is_evaluation_only(tmp_path, monkeypatch, kind, ledger, accepted):
    from asg.perception import evaluation, training
    from asg.utils import config

    path = Path(__file__).resolve().parents[2] / "scripts/run_phase1_job.py"
    spec = importlib.util.spec_from_file_location("phase1_worker_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder = tmp_path / "outputs" / ledger
    folder.mkdir(parents=True)
    cfg, result = folder / "config.json", folder / "return.json"
    cfg.write_text('{"fixture": true}')
    monkeypatch.setattr(config, "get_repo_root", lambda: tmp_path)
    monkeypatch.setattr(evaluation, "run_evaluation", lambda *args: {"status": "fixture"})
    monkeypatch.setattr(training, "run_training", lambda *args: {"status": "fixture"})
    monkeypatch.setattr(sys, "argv", [str(path), kind, str(cfg), str(result)])
    if accepted:
        module.main()
        assert json.loads(result.read_text()) == {"status": "fixture"}
    else:
        with pytest.raises(SystemExit, match="2"):
            module.main()
        assert not result.exists()
