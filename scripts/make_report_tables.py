"""Generate and reconcile all report tables directly from raw JSON result files.

No hand-typed numbers. Reconciles:
- E1: Detector benchmark (precision, recall, mAP50, mAP50-95)
- E2: Calibration metrics (ECE-15 uncalibrated vs calibrated, Platt parameters)
- E3: Spatial belief filter ablation (latency, value protected, Wilcoxon p-value)
- E4: Solver scalability (Multi-LP vs ORIGAMI across target counts)
- E5/F1: Decisive sensor sweep across 9 noise levels and paired differences
- E6: Component ablation under Variant A (Rational and SUQR)
- E7: Scaling & robustness (labeled as legacy exploratory run)
- E8: Measured CPU latency breakdown
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Result file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_tables() -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"

    # 1. E1 Detector
    e1_json = load_json(res_dir / "E1" / "e1_detector_benchmark.json")
    e1_m = e1_json["zero_leakage_eval"]["metrics"]
    e1_lat = e1_json["zero_leakage_eval"]["latency_ms"]

    # 2. E2 Calibration
    e2_json = load_json(res_dir / "E2" / "e2_calibration_metrics.json")
    e2_clean = e2_json["noise_sweep"][0]
    e2_platt = e2_json["platt_params"]

    # 3. E3 Belief Filter
    e3_json = load_json(res_dir / "E3" / "e3_belief_ablation.json")
    e3_conds = e3_json["conditions"]
    e3_test = e3_json["hypothesis_test_bayes_vs_legacy"]

    # 4. E4 Solver
    e4_json = load_json(res_dir / "E4" / "e4_scaling_benchmark.json")
    b25 = e4_json["benchmarks"][0]
    b400 = e4_json["benchmarks"][2]
    speedup_25 = b25["lp_time_ms"] / b25["origami_time_ms"]
    speedup_400 = b400["lp_time_ms"] / b400["origami_time_ms"]

    # 5. F1 Decisive Benchmark
    f1_json = load_json(res_dir / "F1_decisive" / "f1_decisive_benchmark.json")
    f1_summary = f1_json["summary"]

    # 6. E6 Ablation
    e6_json = load_json(res_dir / "F1_decisive" / "e6_ablation_variant_a.json")

    # 7. E7 Robustness
    e7_json = load_json(res_dir / "E7" / "e7_robustness.json")

    # 8. E8 Latency
    e8_json = load_json(res_dir / "E8" / "e8_latency_breakdown.json")
    e8_stages = e8_json["stages"]

    # 9. Regime Sweep (Part B Benchmark)
    regime_json_path = res_dir / "regime_sweep" / "regime_sweep_results.json"
    regime_data = load_json(regime_json_path) if regime_json_path.exists() else None

    # 10. Variant Main Decisive Audit
    vmain_json_path = res_dir / "regime_sweep" / "variant_main_decisive_sweep.json"
    vmain_data = load_json(vmain_json_path) if vmain_json_path.exists() else None

    # Generate Markdown Appendix Table for all 35 conditions
    if vmain_data:
        md_lines = [
            "# Appendix: 35-Condition Benchmark Evaluation (Variant Main & Variant A)",
            "",
            "**Holm-Bonferroni Scope:** Whole family of 35 conditions simultaneously adjusted.",
            "**Evaluation Protocol:** 100 frozen evaluation seeds (2000..2099) under Common Random Numbers (CRN).",
            r"**Resource Budget:** $m$ counts total patrol units ($\sum c_i \le m$); coverage fraction is $m/N$.",
            "",
            r"| ID | Grid | Targets $N$ | Budget $m$ | Cov Frac ($m/N$) | $\sigma$ | Arrival | NoDet (Main) | ASG (Main) | Perf (Main) | $\Delta$(ASG - NoDet) | 95% CI | MDE | Steps Differ (%) | Holm $p$ | Perf Gain | Perf Holm $p$ |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for c in vmain_data["conditions"]:
            cid = c["condition_id"]
            gr = c["grid"]
            tn = c["targets_N"]
            bm = c["budget_m"]
            cf = f"{c['coverage_fraction']:.2f}"
            sig = f"{c['noise_sigma']:.2f}"
            arr = c["arrival_mult"]
            s = c["scores"]
            asg_diff = c["asg_minus_nodetect"]
            perf_diff = c["perfect_minus_nodetect"]

            ci_str = f"[{asg_diff['ci_95'][0]:.4f}, {asg_diff['ci_95'][1]:.4f}]"
            diff_pct = f"{asg_diff['steps_differ_fraction_pct']:.1f}%"
            perf_ci = f"[{perf_diff['ci_95'][0]:.4f}, {perf_diff['ci_95'][1]:.4f}]"

            md_lines.append(
                f"| {cid} | {gr} | {tn} | {bm:.1f} | {cf} | {sig} | {arr} | "
                f"{s['NoDetect_Main']:.4f} | {s['ASG_Main']:.4f} | {s['Perfect_Main']:.4f} | "
                f"{asg_diff['mean_diff']:+.4f} | {ci_str} | {asg_diff['mde_ci_half_width']:.4f} | "
                f"{diff_pct} | {asg_diff['holm_p_adjusted']:.4f} | {perf_diff['mean_diff']:+.4f} | {perf_diff['holm_p_adjusted']:.4f} |"
            )

        app_file = root / "docs" / "appendix_regime_sweep_table.md"
        with open(app_file, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"Generated 35-condition appendix table to {app_file}")

    reconciled = {
        "E1": {
            "mAP50": float(e1_m["mAP50"]),
            "mAP50_95": float(e1_m["mAP50_95"]),
            "precision": float(e1_m["precision"]),
            "recall": float(e1_m["recall"]),
            "latency_total_ms": float(e1_lat["total"]),
        },
        "E2": {
            "ece_uncalibrated": float(e2_clean["raw"]["ece_15"]),
            "ece_calibrated_platt": float(e2_clean["platt"]["ece_15"]),
            "ece_calibrated_isotonic": float(e2_clean["isotonic"]["ece_15"]),
            "platt_a": float(e2_platt["a"]),
            "platt_b": float(e2_platt["b"]),
        },
        "E3": {
            "latency_no_memory": float(e3_conds["no_memory"]["mean_detection_latency"]["mean"]),
            "latency_legacy_decay": float(
                e3_conds["legacy_decay"]["mean_detection_latency"]["mean"]
            ),
            "latency_bayes_filter": float(
                e3_conds["bayes_filter"]["mean_detection_latency"]["mean"]
            ),
            "protected_bayes_filter": float(
                e3_conds["bayes_filter"]["fraction_value_protected"]["mean"]
            ),
            "wilcoxon_p_val": float(e3_test["p_value"]),
        },
        "E4": {
            "speedup_25": float(round(speedup_25, 1)),
            "speedup_400": float(round(speedup_400, 1)),
        },
        "F1_sweep": {
            planner: {
                s_key: float(f1_summary[planner][s_key]["mean"]) for s_key in f1_summary[planner]
            }
            for planner in f1_summary
        },
        "E6": {
            "full_rational": float(e6_json["rational_attacker"]["Full_ASG"]["mean"]),
            "full_suqr": float(e6_json["suqr_attacker"]["Full_ASG"]["mean"]),
        },
        "E7": {
            "m_1_gain": float(e7_json["budget_sweep"]["m_1.0"]["protection_gain"]),
            "m_2_gain": float(e7_json["budget_sweep"]["m_2.0"]["protection_gain"]),
            "m_4_gain": float(e7_json["budget_sweep"]["m_4.0"]["protection_gain"]),
            "grid_15x15_prot": float(e7_json["grid_scaling"]["15x15"]["ours_protected"]),
            "note": "Phase 7 legacy exploratory run (Variant Main, seeds 40000..40019)",
        },
        "E8": {
            "yolo_detection_ms": float(e8_stages["yolo_thermal_detection"]["latency_ms"]),
            "calibration_ms": float(e8_stages["probability_calibration"]["latency_ms"]),
            "bayes_filter_ms": float(e8_stages["bayesian_belief_filter"]["latency_ms"]),
            "origami_solver_ms": float(e8_stages["origami_game_solver"]["latency_ms"]),
            "comb_sampling_ms": float(e8_stages["comb_sampling"]["latency_ms"]),
            "total_latency_ms": float(e8_json["end_to_end_latency_ms"]),
            "fps": float(e8_json["end_to_end_fps"]),
        },
        "regime_sweep": {
            "conditions_evaluated": len(regime_data["regime_results"]) if regime_data else 0,
            "version": regime_data.get("version", "unknown") if regime_data else "unknown",
            "cond_1_asg_diff": regime_data["regime_results"][0]["paired_comparisons"][
                "ASG_vs_NoDetect_VarA"
            ]["mean_diff"]
            if regime_data
            else 0.0,
            "cond_1_vara_vs_main": regime_data["regime_results"][0]["paired_comparisons"][
                "Variant_A_vs_Main_ASG"
            ]["mean_diff"]
            if regime_data
            else 0.0,
        },
    }

    out_file = res_dir / "reconciled_report_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(reconciled, f, indent=2)

    print(f"Successfully reconciled all report metrics to {out_file}")
    return reconciled


if __name__ == "__main__":
    generate_tables()
