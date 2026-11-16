"""Test that every reported number in reconciled_report_metrics.json matches the raw JSON results."""

import json
from pathlib import Path

import pytest


def test_reconciled_numbers_match_raw_artifacts():
    root = Path(__file__).resolve().parent.parent.parent
    res_dir = root / "results"

    rec_path = res_dir / "reconciled_report_metrics.json"
    if not rec_path.exists():
        pytest.skip("Local historical results are excluded from the source distribution")
    with open(rec_path) as f:
        rec = json.load(f)

    # 1. Check E1
    with open(res_dir / "E1" / "e1_detector_benchmark.json") as f:
        e1 = json.load(f)
    assert rec["E1"]["mAP50"] == e1["zero_leakage_eval"]["metrics"]["mAP50"]
    assert rec["E1"]["precision"] == e1["zero_leakage_eval"]["metrics"]["precision"]
    assert rec["E1"]["recall"] == e1["zero_leakage_eval"]["metrics"]["recall"]

    # 2. Check E3
    with open(res_dir / "E3" / "e3_belief_ablation.json") as f:
        e3 = json.load(f)
    assert (
        rec["E3"]["latency_bayes_filter"]
        == e3["conditions"]["bayes_filter"]["mean_detection_latency"]["mean"]
    )
    assert (
        rec["E3"]["latency_legacy_decay"]
        == e3["conditions"]["legacy_decay"]["mean_detection_latency"]["mean"]
    )

    # 3. Check E8
    with open(res_dir / "E8" / "e8_latency_breakdown.json") as f:
        e8 = json.load(f)
    assert rec["E8"]["total_latency_ms"] == e8["end_to_end_latency_ms"]
    assert rec["E8"]["yolo_detection_ms"] == e8["stages"]["yolo_thermal_detection"]["latency_ms"]
    assert rec["E8"]["origami_solver_ms"] == e8["stages"]["origami_game_solver"]["latency_ms"]

    # 4. Check F1 sweep zero-noise bit identity
    with open(res_dir / "F1_decisive" / "f1_decisive_benchmark.json") as f:
        f1 = json.load(f)
    asg_a_0 = f1["summary"]["B4_Ours_VarA"]["sigma_0.00"]["mean"]
    nodet_0 = f1["summary"]["A_NoDetect"]["sigma_0.00"]["mean"]
    perfect_0 = f1["summary"]["A_Perfect"]["sigma_0.00"]["mean"]
    assert asg_a_0 == nodet_0
    assert asg_a_0 == perfect_0

    # 5. Check F1 sweep noise invariance for detector-free planners
    for p in [
        "B0_Uniform",
        "B1_Static_SSE_Main",
        "B1_Static_SSE_VarA",
        "A_NoDetect",
        "B8_ValueGreedy",
        "B10_Prior_Prop",
        "B11_Value_Prop",
        "B5_Oracle",
    ]:
        means = [f1["summary"][p][f"sigma_{s:.2f}"]["mean"] for s in f1["noise_sigmas"]]
        assert len(set(means)) == 1, f"Planner {p} has non-constant values across sigma: {means}"
