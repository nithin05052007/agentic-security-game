"""Prevent fabricated E1 fallback scores and unlogged leakage figures."""

import hashlib
import json

import yaml

from asg.eval.detector_reports import evaluation_records, generate_e1_tables, plot_e1_evaluations


def test_historical_benchmark_does_not_generate_current_claims(tmp_path):
    e1 = tmp_path / "E1"
    e1.mkdir()
    (e1 / "e1_detector_benchmark.json").write_text('{"zero_leakage_eval": {}}')
    assert generate_e1_tables(tmp_path) == {}
    plot_e1_evaluations(tmp_path)
    assert not list(e1.glob("*.png"))
    assert not list(e1.glob("*.pdf"))
    assert not list(e1.glob("*.md"))


def test_saved_fixture_values_and_unknowns_are_preserved(tmp_path):
    """Values here are synthetic test records, never research measurements."""
    run = tmp_path / "E1/test-fixture"
    run.mkdir(parents=True)
    logical = {"fixture": True}
    config_hash = hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()
    sha = "f" * 40  # Stub revision, restricted to a temporary unit-test fixture.
    config = {
        "logical_config": logical,
        "config_hash": config_hash,
        "git_sha": sha,
        "config": {"seed": 17},
    }
    record = {
        "status": "completed",
        "seed": 17,
        "git_sha": sha,
        "config_hash": config_hash,
        "unmeasured": ["AP by object size"],
        "evaluation": {
            "schema_version": "3.0",
            "metrics": {"mAP50": 0.1234},
            "per_class_AP50": {"human": None},
            "per_class_AP50_95": {"human": None},
            "per_class_ground_truth_count": {"human": 0},
            "latency_ms": {"total": None},
            "fps_scope": "Test fixture scope",
            "f1_scope": "Test fixture aggregate",
            "conf_threshold": 0.001,
            "nms_iou_threshold": 0.7,
            "curve_class_ids": [0],
            "curves": [{"x": [0, 1], "y": [[1, 0]], "x_label": "Recall", "y_label": "Precision"}],
            "confusion_matrix": {
                "matrix": [[0, 0], [0, 0]],
                "class_names": ["human", "background"],
            },
        },
    }
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    (run / "metrics.json").write_text(json.dumps(record))
    (run / "git_sha.txt").write_text(sha)
    (run / "env.txt").write_text("Unit-test fixture, not a real experiment")
    table = next(iter(generate_e1_tables(tmp_path).values()))
    assert "0.1234" in table
    assert "TODO: not yet measured" in table
    assert "0.5105" not in table  # The removed fabricated fallback.
    assert "211 frames" not in table
    plot_e1_evaluations(tmp_path)
    for name in ("curve_0.png", "curve_0.pdf", "confusion.png", "confusion.pdf"):
        assert (run / name).stat().st_size > 0
    config["logical_config"]["fixture"] = False
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    assert evaluation_records(tmp_path) == []
