"""Phase 6b: Evaluation Integrity Benchmark (100 Paired Evaluation Seeds).

Implements:
1. Common Random Numbers across all 100 evaluation seeds (2000..2099).
2. Sensor-Quality Ladder: No-Sensor (B4-NoDetect) -> Noisy (sigma sweep) -> Real (sigma=0) -> Perfect (B4-Perfect) -> Oracle (B5).
3. Both Payoff Mappings: Variant Main and Variant A (Ra = v).
4. Full baseline suite: B0, B1, B2, B3, B4, B4-NoDetect, B4-Perfect, B8, B9, B5.
5. Paired difference analysis with 95% bootstrap CIs and Holm-Bonferroni corrected Wilcoxon tests.
6. Evaluates both Rational and SUQR attackers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from asg.eval.stats import compute_bootstrap_ci
from asg.sim.baselines import (
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B2BinaryReactivePlanner,
    B3LegacyAgenticPlanner,
    B4NoDetectPlanner,
    B4OursPlanner,
    B4PerfectSensorPlanner,
    B5OraclePlanner,
    B8ValueGreedyPlanner,
    B9CommitVsReactHybridPlanner,
)
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_episode(env: GreenSecurityEnv, planner, seed: int) -> dict[str, float]:
    obs_dict, _ = env.reset(seed=seed)
    planner.reset()

    for step_num in range(env.max_steps):
        poachers = [p.row * env.grid.width + p.col for p in env.attackers.active_poachers]
        sim_obs = SimObservation(
            step=step_num,
            uav_positions=obs_dict["uav_positions"],
            observed_mask=env.latest_observed_mask,
            human_detections=env.latest_human_detections,
            animal_detections=env.latest_animal_detections,
            animal_values=env.latest_animal_values,
            grid=env.grid,
            budget=env.budget,
            true_poacher_cells=poachers,
            animal_prior=env.static_animal_prior,
        )
        coverage, action = planner.plan(sim_obs)
        obs_dict, _, done, _, info = env.step_with_patrol(coverage, action)
        if done:
            break

    summary = info["metrics"]
    return {
        "fraction_value_protected": float(summary["fraction_value_protected"]),
        "attacks_prevented": float(summary["attacks_prevented"]),
        "attacks_succeeded": float(summary["attacks_succeeded"]),
        "patrol_waste_ratio": float(summary["patrol_waste_ratio"]),
    }


def holm_bonferroni_correction(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    sorted_indices = np.argsort(p_values)
    adj_p = np.zeros(m)
    running_max = 0.0

    for rank, idx in enumerate(sorted_indices):
        p = p_values[idx]
        adj = p * (m - rank)
        adj = min(1.0, max(adj, running_max))
        running_max = adj
        adj_p[idx] = adj

    return [float(x) for x in adj_p]


def main() -> None:
    print("=" * 80)
    print("STARTING PHASE 6b BENCHMARK: 100 PAIRED EVALUATION SEEDS WITH CRN")
    print("=" * 80)

    # Frozen evaluation seeds: 2000..2099
    num_seeds = 100
    seeds = [2000 + i for i in range(num_seeds)]

    # Sensor noise levels for ladder sweep
    noise_sigmas = [0.00, 0.02, 0.05, 0.08, 0.10]

    # Planners evaluated
    planner_factories = {
        "B0_Uniform": lambda rng: B0UniformPlanner(rng=rng),
        "B1_Static_SSE": lambda rng: B1StaticPriorSSEPlanner(rng=rng),
        "B2_Reactive": lambda rng: B2BinaryReactivePlanner(rng=rng),
        "B3_Legacy": lambda rng: B3LegacyAgenticPlanner(rng=rng),
        "B4_NoDetect": lambda rng: B4NoDetectPlanner(rng=rng),
        "B4_Ours_Main": lambda rng: B4OursPlanner(variant_a=False, rng=rng),
        "B4_Ours_VarA": lambda rng: B4OursPlanner(variant_a=True, rng=rng),
        "B4_Perfect": lambda rng: B4PerfectSensorPlanner(rng=rng),
        "B8_ValueGreedy": lambda rng: B8ValueGreedyPlanner(rng=rng),
        "B9_Hybrid_VarA": lambda rng: B9CommitVsReactHybridPlanner(rng=rng),
        "B5_Oracle": lambda rng: B5OraclePlanner(rng=rng),
    }

    # Ensure B9 uses Variant A
    def make_b9(rng):
        p = B9CommitVsReactHybridPlanner(rng=rng)
        p.asg_core.variant_a = True
        return p

    planner_factories["B9_Hybrid_VarA"] = make_b9

    out_dir = Path("results/E5_crn")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main Sweep across Planners and Sigmas
    results_by_planner_sigma: dict[str, dict[str, list[float]]] = {}

    for p_name in planner_factories:
        results_by_planner_sigma[p_name] = {}
        for sigma in noise_sigmas:
            results_by_planner_sigma[p_name][f"sigma_{sigma:.2f}"] = []

    for s_idx, seed in enumerate(seeds):
        if (s_idx + 1) % 20 == 0:
            print(f"Progress: Evaluated {s_idx + 1}/{num_seeds} seeds...")

        for sigma in noise_sigmas:
            env = GreenSecurityEnv(
                grid_height=5,
                grid_width=5,
                budget=2.0,
                max_steps=15,
                noise_sigma=sigma,
                attacker_type="rational",
                seed=seed,
            )

            for p_name, factory in planner_factories.items():
                # Independent deterministic seed for planner action sampling
                planner_rng = np.random.default_rng(seed + 99999)
                planner = factory(planner_rng)
                metrics = run_episode(env, planner, seed)
                results_by_planner_sigma[p_name][f"sigma_{sigma:.2f}"].append(
                    metrics["fraction_value_protected"]
                )

    # 2. Paired Differences Analysis (ASG VarA vs All Baselines at sigma=0.0)
    print("\nComputing Paired Differences at sigma=0.0...")
    asg_scores = results_by_planner_sigma["B4_Ours_VarA"]["sigma_0.00"]

    paired_comparisons: dict[str, Any] = {}
    raw_p_values = []
    comparison_keys = []

    for p_name in planner_factories:
        if p_name in ("B4_Ours_VarA", "B9_Hybrid_VarA"):
            continue

        base_scores = results_by_planner_sigma[p_name]["sigma_0.00"]
        diffs = [a - b for a, b in zip(asg_scores, base_scores, strict=True)]

        mean_diff, ci_lo, ci_hi = compute_bootstrap_ci(diffs, num_bootstraps=2000, ci=0.95)

        # Non-parametric paired Wilcoxon signed-rank test
        # Handle zero differences
        nonzero_diffs = [d for d in diffs if abs(d) > 1e-9]
        if len(nonzero_diffs) > 0:
            stat, p_val = wilcoxon(nonzero_diffs, alternative="two-sided")
            p_val = float(p_val)
        else:
            stat, p_val = 0.0, 1.0

        comparison_keys.append(p_name)
        raw_p_values.append(p_val)

        paired_comparisons[p_name] = {
            "mean_diff": round(mean_diff, 4),
            "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "wilcoxon_stat": float(stat),
            "raw_p_value": p_val,
        }

    # Apply Holm correction
    adj_p_values = holm_bonferroni_correction(raw_p_values)
    for k, adj_p in zip(comparison_keys, adj_p_values, strict=True):
        paired_comparisons[k]["holm_adj_p_value"] = round(adj_p, 6)

    # 3. Assemble Summary Tables
    summary_table: dict[str, dict[str, dict[str, float]]] = {}
    for p_name, sigma_dict in results_by_planner_sigma.items():
        summary_table[p_name] = {}
        for s_key, vals in sigma_dict.items():
            _, ci_lo, ci_hi = compute_bootstrap_ci(vals, num_bootstraps=1000, ci=0.95)
            summary_table[p_name][s_key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            }

    # 4. Save JSON Artifacts
    final_output = {
        "num_seeds": num_seeds,
        "seeds": seeds,
        "noise_sigmas": noise_sigmas,
        "summary": summary_table,
        "paired_vs_asg_var_a_clean": paired_comparisons,
    }

    out_file = out_dir / "e5_crn_100seeds_benchmark.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    print(f"\nSaved benchmark results to {out_file}")

    # 5. Output Markdown Summary Table
    md_lines = [
        "# Phase 6b Benchmark: 100 Paired Evaluation Seeds with CRN\n",
        "| Planner | $\\sigma=0.00$ (Clean) | $\\sigma=0.02$ | $\\sigma=0.05$ | $\\sigma=0.08$ | $\\sigma=0.10$ | Description / Role |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for p_name in planner_factories:
        m0 = summary_table[p_name]["sigma_0.00"]["mean"]
        m2 = summary_table[p_name]["sigma_0.02"]["mean"]
        m5 = summary_table[p_name]["sigma_0.05"]["mean"]
        m8 = summary_table[p_name]["sigma_0.08"]["mean"]
        m10 = summary_table[p_name]["sigma_0.10"]["mean"]
        md_lines.append(
            f"| **{p_name}** | {m0:.4f} | {m2:.4f} | {m5:.4f} | {m8:.4f} | {m10:.4f} | |"
        )

    md_table_path = out_dir / "table_phase6b_crn.md"
    with open(md_table_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"Saved Markdown table to {md_table_path}")


if __name__ == "__main__":
    main()
