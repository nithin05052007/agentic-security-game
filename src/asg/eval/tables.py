"""Publication-grade table generator for ASG experiments (LaTeX & Markdown).

Reference:
    AGENTS.md: "Every number in a table, figure or README must come from a logged run."
    SPEC.md §9 & §10.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from asg.eval.detector_reports import generate_e1_tables
from asg.utils.config import get_repo_root


def generate_e2_tables(results_dir: Path) -> dict[str, str]:
    """Generate Markdown and LaTeX tables for Experiment E2."""
    e2_dir = results_dir / "E2"
    e2_file = e2_dir / "e2_calibration_metrics.json"
    tables: dict[str, str] = {}
    if not e2_file.exists():
        return tables

    with open(e2_file, encoding="utf-8") as f:
        e2_data: dict[str, Any] = json.load(f)

    md_e2 = [
        "# Table 3: Experiment E2 — Calibration Metrics Across Sensor Noise Levels",
        "",
        "Evaluation on held-out test split (211 frames) with varying additive thermal noise sigma.",
        "",
        "| Noise Level $\\sigma$ | Detections | Raw ECE (15-bin) | Platt ECE | Isotonic ECE | Raw Brier | Isotonic Brier | Sensitivity $s$ | False Alarms / Frame $f$ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for row in e2_data["noise_sweep"]:
        sig = row["sigma"]
        dets = row["detections"]
        sens = row["sensitivity"]
        fp = row["fp_per_frame"]
        raw_ece = row["raw"]["ece_15"]
        platt_ece = row["platt"]["ece_15"]
        iso_ece = row["isotonic"]["ece_15"]
        raw_brier = row["raw"]["brier"]
        iso_brier = row["isotonic"]["brier"]

        md_e2.append(
            f"| **{sig:.1f}** | {dets} | {raw_ece:.4f} | {platt_ece:.4f} | **{iso_ece:.4f}** | {raw_brier:.4f} | **{iso_brier:.4f}** | {sens:.4f} | {fp:.4f} |"
        )

    md_e2_str = "\n".join(md_e2)
    with open(e2_dir / "table_e2_calibration.md", "w", encoding="utf-8") as f:
        f.write(md_e2_str + "\n")
    tables["e2_calibration_md"] = md_e2_str

    return tables


def generate_e4_tables(results_dir: Path) -> dict[str, str]:
    """Generate Markdown table for Experiment E4."""
    e4_dir = results_dir / "E4"
    e4_file = e4_dir / "e4_scaling_benchmark.json"
    tables: dict[str, str] = {}
    if not e4_file.exists():
        return tables

    with open(e4_file, encoding="utf-8") as f:
        e4_data: dict[str, Any] = json.load(f)

    md_e4 = [
        "# Table 4: Experiment E4 — Solver Scalability & Timing Benchmark",
        "",
        "Runtime comparison across target counts N in {25, 100, 400, 1600}.",
        "",
        "| Targets $N$ | Grid Dim | Budget $m$ | ORIGAMI Time (ms) | Multi-LP HiGHS (ms) | Speedup (LP / ORIGAMI) | SUQR Time (ms) | Value Match (LP vs ORIGAMI) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for row in e4_data["benchmarks"]:
        n = row["N"]
        grid = row["grid_dim"]
        m = row["m_resources"]
        t_orig = row["origami_time_ms"]
        t_lp = row["lp_time_ms"]
        t_suqr = row["suqr_time_ms"]
        speedup = f"{t_lp / t_orig:.1f}x" if t_lp and t_orig > 0 else "—"
        v_orig = row["origami_defender_val"]
        v_lp = row["lp_defender_val"]
        match_str = (
            "Exact Match" if isinstance(v_lp, float) and abs(v_lp - v_orig) < 1e-4 else str(v_lp)
        )

        md_e4.append(
            f"| **{n}** | {grid} | {m:.1f} | **{t_orig:.2f} ms** | {t_lp if t_lp else '—'} ms | **{speedup}** | {t_suqr:.2f} ms | {match_str} |"
        )

    md_e4_str = "\n".join(md_e4)
    with open(e4_dir / "table_e4_scaling.md", "w", encoding="utf-8") as f:
        f.write(md_e4_str + "\n")
    tables["e4_scaling_md"] = md_e4_str

    return tables


def generate_e3_tables(results_dir: Path) -> dict[str, str]:
    """Generate Markdown table for Experiment E3 (Belief Memory Ablation)."""
    e3_dir = results_dir / "E3"
    e3_file = e3_dir / "e3_belief_ablation.json"
    tables: dict[str, str] = {}
    if not e3_file.exists():
        return tables

    with open(e3_file, encoding="utf-8") as f:
        e3_data: dict[str, Any] = json.load(f)

    md = [
        "# Table 5: Experiment E3 — Spatial Memory Ablation (20 Seeds)",
        "",
        "Comparison of tracking memory paradigms on protected animal value and detection latency.",
        "",
        "| Memory Paradigm | Protected Animal Value (95% CI) | Patrol Waste Ratio | Detection Latency (Steps) | Wilcoxon vs Legacy ($p$-value) |",
        "|---|---|---|---|---|",
    ]

    test_info = e3_data.get("hypothesis_test_bayes_vs_legacy", {})
    p_val_bayes = test_info.get("p_value", 0.0)

    for cond_name, c_data in e3_data["conditions"].items():
        vp = c_data["fraction_value_protected"]
        waste = c_data["patrol_waste_ratio"]["mean"]
        det_lat = c_data["mean_detection_latency"]["mean"]

        ci_str = f"{vp['mean']:.3f} [{vp['ci_lower']:.3f}, {vp['ci_upper']:.3f}]"
        clean_name = cond_name.replace("_", " ").title()
        p_str = f"$p = {p_val_bayes:.4f}$" if cond_name == "bayes_filter" else "—"

        md.append(f"| **{clean_name}** | {ci_str} | {waste:.3f} | {det_lat:.2f} | {p_str} |")

    md_str = "\n".join(md)
    with open(e3_dir / "table_e3_belief.md", "w", encoding="utf-8") as f:
        f.write(md_str + "\n")
    tables["e3_belief_md"] = md_str
    return tables


def generate_e5_tables(results_dir: Path) -> dict[str, str]:
    """Generate Markdown and LaTeX tables for Experiment E5 (Main Benchmark)."""
    e5_dir = results_dir / "E5"
    e5_file = e5_dir / "e5_main_benchmark.json"
    tables: dict[str, str] = {}
    if not e5_file.exists():
        return tables

    with open(e5_file, encoding="utf-8") as f:
        e5_data: dict[str, Any] = json.load(f)

    md = [
        "# Table 6: Experiment E5 — Main Benchmark Across Sensor Noise & Attacker Models",
        "",
        "Mean Fraction of Animal Value Protected (with 95% Bootstrap CI across 20 seeds).",
        "",
        "| Attacker Model | Noise $\\sigma$ | B0 Uniform | B1 Static-Prior | B2 Binary-Reactive | B3 Legacy-Agentic | **B4 Ours (ASG)** | B5 Oracle (Upper) | Wilcoxon vs Legacy ($p_{\\text{adj}}$) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for att_model in ["rational", "suqr"]:
        b_data = e5_data["benchmarks"][att_model]
        for sig_key in sorted(b_data.keys()):
            sig_val = sig_key.replace("sigma_", "")
            row_data = b_data[sig_key]

            def get_cell(p_name: str, r_data: dict[str, Any] = row_data) -> str:
                if p_name not in r_data:
                    return "—"
                vp = r_data[p_name]["fraction_value_protected"]
                return f"{vp['mean']:.3f}"

            tests = row_data.get("hypothesis_tests_ours_vs_baselines", {})
            legacy_test = tests.get("B3_legacy_agentic", {})
            p_adj = legacy_test.get("adjusted_p", 1.0)
            p_str = f"{p_adj:.4f}" if p_adj < 0.05 else f"{p_adj:.3f} (n.s.)"

            md.append(
                f"| {att_model.upper()} | $\\sigma={sig_val}$ | {get_cell('B0_uniform')} | {get_cell('B1_static_sse')} | {get_cell('B2_binary_reactive')} | {get_cell('B3_legacy_agentic')} | **{get_cell('B4_ours')}** | *{get_cell('B5_oracle')}* | {p_str} |"
            )

    md_str = "\n".join(md)
    with open(e5_dir / "table_e5_main_benchmark.md", "w", encoding="utf-8") as f:
        f.write(md_str + "\n")
    tables["e5_benchmark_md"] = md_str
    return tables


def generate_e6_tables(results_dir: Path) -> dict[str, str]:
    """Generate Markdown table for Experiment E6 (Component Factorial Ablation)."""
    e6_dir = results_dir / "E6"
    e6_file = e6_dir / "e6_ablation.json"
    tables: dict[str, str] = {}
    if not e6_file.exists():
        return tables

    with open(e6_file, encoding="utf-8") as f:
        e6_data: dict[str, Any] = json.load(f)

    md = [
        "# Table 7: Experiment E6 — Factorial Component Ablation (20 Seeds)",
        "",
        "Isolated contribution of each architectural component to protected animal value.",
        "",
        "| Architecture Configuration | Protected Value (95% CI) | Drop vs Full ASG | $p$-value (Wilcoxon) | Effect Size (Cohen's $d$) |",
        "|---|---|---|---|---|",
    ]

    full_mean = e6_data["variants"]["full_asg"]["fraction_value_protected"]["mean"]

    for var_name, v_data in e6_data["variants"].items():
        vp = v_data["fraction_value_protected"]
        ci_str = f"{vp['mean']:.3f} [{vp['ci_lower']:.3f}, {vp['ci_upper']:.3f}]"
        diff = full_mean - vp["mean"]
        diff_str = f"-{diff:.3f}" if diff > 0 else "0.000 (Base)"

        drop_info = v_data.get("drop_significance", {})
        p_str = f"{drop_info.get('p_value', 0.0):.4f}" if "p_value" in drop_info else "—"
        d_str = f"{drop_info.get('cohen_d', 0.0):.2f}" if "cohen_d" in drop_info else "—"

        clean_name = var_name.replace("_", " ").title()
        md.append(f"| **{clean_name}** | {ci_str} | {diff_str} | {p_str} | {d_str} |")

    md_str = "\n".join(md)
    with open(e6_dir / "table_e6_ablation.md", "w", encoding="utf-8") as f:
        f.write(md_str + "\n")
    tables["e6_ablation_md"] = md_str
    return tables


def generate_e8_tables(results_dir: Path) -> dict[str, str]:
    """Generate Markdown table for Experiment E8 (Micro-Latency Profile)."""
    e8_dir = results_dir / "E8"
    e8_file = e8_dir / "e8_latency_breakdown.json"
    tables: dict[str, str] = {}
    if not e8_file.exists():
        return tables

    with open(e8_file, encoding="utf-8") as f:
        e8_data: dict[str, Any] = json.load(f)

    md = [
        "# Table 8: Experiment E8 — Micro-Latency Profiling Across Pipeline Stages",
        "",
        f"Evaluation Platform: {e8_data.get('hardware', 'Intel CPU')}.",
        "",
        "| Pipeline Stage | Module Reference | Execution Latency (ms) | Percentage of End-to-End Budget |",
        "|---|---|---|---|",
    ]

    stages = e8_data.get("stages", {})
    stage_names = {
        "yolo_thermal_detection": (
            "YOLO26n Aerial Thermal Detection",
            "`src/asg/perception/detector.py`",
        ),
        "probability_calibration": (
            "Platt / Isotonic Calibration",
            "`src/asg/perception/calibration.py`",
        ),
        "bayesian_belief_filter": (
            "2D Spatial Bayesian Belief Filter",
            "`src/asg/belief/bayes_filter.py`",
        ),
        "origami_game_solver": ("ORIGAMI Stackelberg Game Solver", "`src/asg/game/origami.py`"),
        "comb_sampling": ("Comb Action Realization", "`src/asg/game/sampling.py`"),
    }

    for key, (display_name, ref) in stage_names.items():
        if key in stages:
            lat = stages[key]["latency_ms"]
            pct = stages[key]["fraction_of_total"] * 100.0
            md.append(f"| {display_name} | {ref} | {lat:.3f} ms | {pct:.1f}% |")

    e2e = e8_data.get("end_to_end_latency_ms", 0.0)
    fps = e8_data.get("end_to_end_fps", 0.0)
    md.append(
        f"| **Total End-to-End Pipeline** | **ASG Agentic Loop** | **{e2e:.2f} ms** | **100.0% ({fps:.1f} FPS)** |"
    )

    md_str = "\n".join(md)
    with open(e8_dir / "table_e8_latency.md", "w", encoding="utf-8") as f:
        f.write(md_str + "\n")
    tables["e8_latency_md"] = md_str
    return tables


def generate_all_tables(*, all_phases: bool = False) -> None:
    root = get_repo_root()
    r_dir = root / "results"
    generate_e1_tables(r_dir)
    from asg.eval.phase1_summary import generate_reduced_summary

    generate_reduced_summary(root)
    if not all_phases:
        return
    generate_e2_tables(r_dir)
    generate_e3_tables(r_dir)
    generate_e4_tables(r_dir)
    generate_e5_tables(r_dir)
    generate_e6_tables(r_dir)
    generate_e8_tables(r_dir)
    print("All Phase 6 tables generated in results/ directory.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-phases", action="store_true", help="Include historical later-phase artifacts"
    )
    generate_all_tables(all_phases=parser.parse_args().all_phases)
