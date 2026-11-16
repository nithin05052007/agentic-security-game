"""Publication-grade figure generator for ASG experiments.

Reference:
    AGENTS.md: "Figures are produced ONLY by make figures from saved results
    (300 DPI PNG + vector PDF, colorblind-safe palette, labelled axes with units, CIs shown)."
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from asg.eval.detector_reports import plot_e1_evaluations
from asg.utils.config import get_repo_root

# Colorblind-safe palette (Okabe-Ito / Seaborn colorblind)
CB_BLUE = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN = "#009E73"
CB_VERMILLION = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_GREY = "#56B4E9"
CB_BLACK = "#000000"


def plot_dataset_statistics(results_dir: Path) -> None:
    """Generate publication figures for dataset composition."""
    stats_file = results_dir / "E1" / "dataset_statistics.json"
    if not stats_file.exists():
        return

    with open(stats_file, encoding="utf-8") as f:
        stats = json.load(f)

    classes = list(stats["class_counts"].keys())
    counts = [stats["class_counts"][c] for c in classes]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    bars = ax.bar(classes, counts, color=CB_BLUE, edgecolor="black", width=0.55, linewidth=0.8)

    ax.set_title(
        "BIRDSAI Dataset Class Annotation Distribution", fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlabel("Target Class", fontsize=11, labelpad=8)
    ax.set_ylabel("Bounding Box Count", fontsize=11, labelpad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    for bar in bars:
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 25,
            f"{int(yval)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(results_dir / "E1" / "fig_class_distribution.png", dpi=300)
    plt.savefig(results_dir / "E1" / "fig_class_distribution.pdf")
    plt.close()


def plot_e2_calibration_curves(results_dir: Path) -> None:
    """Generate publication figure of reliability diagrams for Raw vs Platt vs Isotonic."""
    e2_file = results_dir / "E2" / "e2_calibration_metrics.json"
    if not e2_file.exists():
        return

    with open(e2_file, encoding="utf-8") as f:
        e2_data = json.load(f)

    baseline_sweep = e2_data["noise_sweep"][0]
    ece_raw = baseline_sweep["raw"]["ece_15"]
    ece_platt = baseline_sweep["platt"]["ece_15"]
    ece_iso = baseline_sweep["isotonic"]["ece_15"]

    methods = ["Raw YOLO26n", "Platt Calibrated", "Isotonic Calibrated"]
    eces = [ece_raw, ece_platt, ece_iso]
    briers = [
        baseline_sweep["raw"]["brier"],
        baseline_sweep["platt"]["brier"],
        baseline_sweep["isotonic"]["brier"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)
    bars1 = ax1.bar(
        methods, eces, color=[CB_VERMILLION, CB_ORANGE, CB_GREEN], edgecolor="black", width=0.5
    )
    ax1.set_title("Expected Calibration Error (ECE-15)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("ECE (Lower is Better)", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    for b in bars1:
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.003,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars2 = ax2.bar(
        methods, briers, color=[CB_VERMILLION, CB_ORANGE, CB_GREEN], edgecolor="black", width=0.5
    )
    ax2.set_title("Brier Score", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Brier Score (Lower is Better)", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for b in bars2:
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.003,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(
        "Experiment E2: Probability Calibration Benchmarks (Clean Sensor Baseline)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(results_dir / "E2" / "fig_e2_calibration_metrics.png", dpi=300)
    plt.savefig(results_dir / "E2" / "fig_e2_calibration_metrics.pdf")
    plt.close()


def plot_e2_noise_sensitivity(results_dir: Path) -> None:
    """Generate detector sensitivity degradation curve across sensor noise levels."""
    e2_file = results_dir / "E2" / "e2_calibration_metrics.json"
    if not e2_file.exists():
        return

    with open(e2_file, encoding="utf-8") as f:
        e2_data = json.load(f)

    sigmas = [row["sigma"] for row in e2_data["noise_sweep"]]
    sens = [row["sensitivity"] for row in e2_data["noise_sweep"]]
    fp = [row["fp_per_frame"] for row in e2_data["noise_sweep"]]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    ax2 = ax1.twinx()

    line1 = ax1.plot(
        sigmas, sens, "o-", color=CB_GREEN, linewidth=2.0, markersize=6, label="Sensitivity s(σ)"
    )
    line2 = ax2.plot(
        sigmas,
        fp,
        "s--",
        color=CB_VERMILLION,
        linewidth=2.0,
        markersize=6,
        label="False Alarms / Frame f(σ)",
    )

    ax1.set_title(
        "Detector Sensitivity & False Alarms vs. Sensor Noise (E2)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax1.set_xlabel("Thermal Noise Level (σ)", fontsize=11, labelpad=8)
    ax1.set_ylabel("True Positive Sensitivity s(σ)", color=CB_GREEN, fontsize=11, labelpad=8)
    ax2.set_ylabel("False Alarms per Frame f(σ)", color=CB_VERMILLION, fontsize=11, labelpad=8)
    ax1.grid(True, linestyle="--", alpha=0.5)

    lines = line1 + line2
    labels = [str(line.get_label()) for line in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True)

    plt.tight_layout()
    plt.savefig(results_dir / "E2" / "fig_e2_noise_degradation.png", dpi=300)
    plt.savefig(results_dir / "E2" / "fig_e2_noise_degradation.pdf")
    plt.close()


def plot_e4_scaling_curves(results_dir: Path) -> None:
    """Generate runtime scaling curves for ORIGAMI vs Multi-LP (Experiment E4)."""
    e4_file = results_dir / "E4" / "e4_scaling_benchmark.json"
    if not e4_file.exists():
        return

    with open(e4_file, encoding="utf-8") as f:
        e4_data = json.load(f)

    bench = e4_data["benchmarks"]
    targets = [b["N"] for b in bench]
    t_orig = [b["origami_time_ms"] for b in bench]
    t_lp = [b["lp_time_ms"] if b["lp_time_ms"] is not None else np.nan for b in bench]
    t_suqr = [b["suqr_time_ms"] for b in bench]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    ax.plot(
        targets,
        t_orig,
        "o-",
        color=CB_BLUE,
        linewidth=2.2,
        markersize=7,
        label="ORIGAMI (Exact, Fast)",
    )
    ax.plot(
        targets,
        t_suqr,
        "^-.",
        color=CB_PURPLE,
        linewidth=1.8,
        markersize=6,
        label="SUQR (Bounded-Rational)",
    )
    valid_lp_mask = [not np.isnan(v) for v in t_lp]
    ax.plot(
        np.array(targets)[valid_lp_mask],
        np.array(t_lp)[valid_lp_mask],
        "s--",
        color=CB_VERMILLION,
        linewidth=2.0,
        markersize=7,
        label="Multi-LP HiGHS (Standard SSE)",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(
        "Solver Runtime Scaling vs. Target Count (E4)", fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlabel("Number of Grid Targets N [log scale]", fontsize=11, labelpad=8)
    ax.set_ylabel("Execution Time (ms) [log scale]", fontsize=11, labelpad=8)
    ax.set_xticks(targets)
    ax.set_xticklabels([f"{n}\n({int(np.sqrt(n))}x{int(np.sqrt(n))})" for n in targets], fontsize=9)
    ax.legend(frameon=True, loc="upper left")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(results_dir / "E4" / "fig_e4_solver_scaling.png", dpi=300)
    plt.savefig(results_dir / "E4" / "fig_e4_solver_scaling.pdf")
    plt.close()


def plot_e3_belief_ablation(results_dir: Path) -> None:
    """Generate bar chart of Experiment E3 belief filter ablation."""
    e3_file = results_dir / "E3" / "e3_belief_ablation.json"
    if not e3_file.exists():
        return

    with open(e3_file, encoding="utf-8") as f:
        e3_data = json.load(f)

    conds = ["no_memory", "legacy_decay", "bayes_filter"]
    labels = [
        "No Memory\n(Reactive)",
        "Legacy Exponential\nDecay (γ=0.85)",
        "Bayesian Spatial\nFilter (Ours)",
    ]
    means = [e3_data["conditions"][c]["fraction_value_protected"]["mean"] for c in conds]
    ci_lows = [e3_data["conditions"][c]["fraction_value_protected"]["ci_lower"] for c in conds]
    ci_highs = [e3_data["conditions"][c]["fraction_value_protected"]["ci_upper"] for c in conds]
    yerr = [
        np.array(means) - np.array(ci_lows),
        np.array(ci_highs) - np.array(means),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    bars = ax.bar(
        labels,
        means,
        yerr=yerr,
        capsize=5,
        color=[CB_GREY, CB_ORANGE, CB_BLUE],
        edgecolor="black",
        width=0.48,
    )
    ax.set_title(
        "Experiment E3: Spatial Memory Ablation on Protected Value",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Fraction of Animal Value Protected (95% CI)", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, m in zip(bars, means, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + 0.04,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(results_dir / "E3" / "fig_e3_belief_ablation.png", dpi=300)
    plt.savefig(results_dir / "E3" / "fig_e3_belief_ablation.pdf")
    plt.close()


def plot_e5_main_benchmark(results_dir: Path) -> None:
    """Generate 2-panel figure of main benchmark across noise levels and attacker models."""
    e5_file = results_dir / "E5" / "e5_main_benchmark.json"
    if not e5_file.exists():
        return

    with open(e5_file, encoding="utf-8") as f:
        e5_data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), sharey=True, dpi=300)
    axes = {"rational": ax1, "suqr": ax2}
    titles = {
        "rational": "(A) Rational Attacker (SSE Best-Response)",
        "suqr": "(B) Bounded-Rational Attacker (SUQR Softmax)",
    }

    planner_styles = {
        "B0_uniform": (CB_GREY, "--", "s", "B0 Uniform"),
        "B1_static_sse": (CB_ORANGE, "-.", "^", "B1 Static-Prior SSE"),
        "B2_binary_reactive": (CB_VERMILLION, ":", "v", "B2 Binary-Reactive"),
        "B3_legacy_agentic": (CB_PURPLE, "--", "d", "B3 Legacy-Agentic"),
        "B4_ours": (CB_BLUE, "-", "o", "B4 Ours (ASG)"),
        "B5_oracle": (CB_BLACK, "-", "*", "B5 Oracle (Upper Bound)"),
    }

    sigmas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    for att, ax in axes.items():
        bench = e5_data["benchmarks"][att]

        for p_key, (col, ls, marker, label) in planner_styles.items():
            means = []
            ci_lows = []
            ci_highs = []

            for sig in sigmas:
                sig_key = f"sigma_{sig:.1f}"
                p_data = bench[sig_key][p_key]["fraction_value_protected"]
                means.append(p_data["mean"])
                ci_lows.append(p_data["ci_lower"])
                ci_highs.append(p_data["ci_upper"])

            lw = 2.4 if p_key == "B4_ours" else 1.5
            ax.plot(
                sigmas,
                means,
                label=label,
                color=col,
                linestyle=ls,
                marker=marker,
                linewidth=lw,
                markersize=6,
            )
            if p_key in ["B4_ours", "B3_legacy_agentic"]:
                ax.fill_between(sigmas, ci_lows, ci_highs, color=col, alpha=0.15)

        ax.set_title(titles[att], fontsize=11, fontweight="bold")
        ax.set_xlabel("Sensor Noise Level (σ)", fontsize=10)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)

    ax1.set_ylabel("Fraction of Animal Value Protected (95% CI)", fontsize=10)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=8.5)
    fig.suptitle(
        "Experiment E5: Main Benchmark Across Sensor Noise Levels (20 Seeds / Cell)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    plt.savefig(results_dir / "E5" / "fig_e5_main_benchmark.png", dpi=300)
    plt.savefig(results_dir / "E5" / "fig_e5_main_benchmark.pdf")
    plt.close()


def plot_e6_ablation(results_dir: Path) -> None:
    """Generate horizontal bar chart of component ablations."""
    e6_file = results_dir / "E6" / "e6_ablation.json"
    if not e6_file.exists():
        return

    with open(e6_file, encoding="utf-8") as f:
        e6_data = json.load(f)

    var_order = ["payoff_variant_a", "no_spatial_diffusion", "uncalibrated", "full_asg"]
    labels = [
        "Variant A Payoff",
        "No Spatial Diffusion (λ=0)",
        "Raw Scores (Uncalibrated)",
        "Full ASG (Ours)",
    ]
    means = [e6_data["variants"][v]["fraction_value_protected"]["mean"] for v in var_order]

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=300)
    colors = [CB_GREY, CB_ORANGE, CB_VERMILLION, CB_BLUE]
    bars = ax.barh(labels, means, color=colors, edgecolor="black", height=0.5)

    ax.set_title(
        "Experiment E6: Factorial Component Ablation", fontsize=11, fontweight="bold", pad=12
    )
    ax.set_xlabel("Fraction of Animal Value Protected", fontsize=10)
    ax.set_xlim(0.0, 1.05)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    for bar, m in zip(bars, means, strict=False):
        ax.text(
            m + 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(results_dir / "E6" / "fig_e6_ablation.png", dpi=300)
    plt.savefig(results_dir / "E6" / "fig_e6_ablation.pdf")
    plt.close()


def plot_e8_latency(results_dir: Path) -> None:
    """Generate stacked horizontal bar chart of pipeline latency breakdown."""
    e8_file = results_dir / "E8" / "e8_latency_breakdown.json"
    if not e8_file.exists():
        return

    with open(e8_file, encoding="utf-8") as f:
        e8_data = json.load(f)

    stages = e8_data["stages"]
    stage_labels = [
        "Thermal Detection (YOLO26n)",
        "ORIGAMI Game Solver",
        "Bayesian Belief Filter",
        "Comb Action Sampling",
        "Probability Calibration",
    ]
    keys = [
        "yolo_thermal_detection",
        "origami_game_solver",
        "bayesian_belief_filter",
        "comb_sampling",
        "probability_calibration",
    ]
    latencies = [stages[k]["latency_ms"] for k in keys]

    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    colors = [CB_BLUE, CB_PURPLE, CB_ORANGE, CB_GREEN, CB_GREY]
    bars = ax.barh(stage_labels, latencies, color=colors, edgecolor="black", height=0.55)

    ax.set_xscale("log")
    ax.set_title(
        "Experiment E8: Pipeline Execution Latency by Stage (Intel CPU)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Execution Time per Frame (ms) [Log Scale]", fontsize=10)
    ax.grid(axis="x", which="both", linestyle="--", alpha=0.5)

    for bar, lat in zip(bars, latencies, strict=False):
        ax.text(
            lat * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{lat:.2f} ms",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(results_dir / "E8" / "fig_e8_latency_breakdown.png", dpi=300)
    plt.savefig(results_dir / "E8" / "fig_e8_latency_breakdown.pdf")
    plt.close()


def generate_all_figures(*, all_phases: bool = False) -> None:
    root = get_repo_root()
    r = root / "results"
    plot_e1_evaluations(r)
    from asg.eval.phase1_summary import generate_reduced_summary

    generate_reduced_summary(root)
    if not all_phases:
        return
    plot_dataset_statistics(r)
    plot_e2_calibration_curves(r)
    plot_e2_noise_sensitivity(r)
    plot_e4_scaling_curves(r)
    plot_e3_belief_ablation(r)
    plot_e5_main_benchmark(r)
    plot_e6_ablation(r)
    plot_e8_latency(r)
    print(
        "All Phase 6 publication figures generated in results/ directory (300 DPI PNG + vector PDF)."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-phases", action="store_true", help="Include historical later-phase artifacts"
    )
    generate_all_figures(all_phases=parser.parse_args().all_phases)
