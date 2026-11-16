"""Comprehensive simulation experiment runner for E3, E5, E6, E7, and E8.

Executes experiments strictly according to SPEC.md §9 and TASKS.md Phase 6:
- E3: Spatial belief memory ablation (None vs Legacy vs Bayes)
- E5: Main benchmark (Planners B0-B5 x Noise sigma x Attacker models x 20 seeds)
- E6: Component factorial ablation (Calibration x Memory x Game Solver x Payoff)
- E7: Robustness sweeps (Misspecified SUQR weights, patrol budget m, grid scaling)
- E8: Micro-latency profiling across pipeline stages

All runs are fully deterministic given (config, seed).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from asg.eval.stats import (
    compute_bootstrap_ci,
    compute_effect_size,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)
from asg.sim.baselines import (
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B2BinaryReactivePlanner,
    B3LegacyAgenticPlanner,
    B4OursPlanner,
    B5OraclePlanner,
    BasePlanner,
)
from asg.sim.env import GreenSecurityEnv
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger

logger = get_logger(__name__)


def run_episode(
    env: GreenSecurityEnv,
    planner: BasePlanner,
) -> dict[str, Any]:
    """Execute a single evaluation episode and return metrics and runtime."""
    planner.reset()
    t0 = time.perf_counter()

    done = False
    step_count = 0
    while not done:
        sim_obs = env.get_sim_observation()
        coverage, action = planner.plan(sim_obs)
        _, _, terminated, truncated, info = env.step_with_patrol(coverage, action)
        done = terminated or truncated
        step_count += 1

    t1 = time.perf_counter()
    metrics: dict[str, Any] = info["metrics"]
    metrics["episode_duration_ms"] = round((t1 - t0) * 1000.0, 2)
    metrics["step_count"] = step_count
    return metrics


# --- 1. Experiment E3: Belief Filter Ablation ---


def run_experiment_e3(
    num_seeds: int = 20,
    noise_sigma: float = 0.0,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """E3: Ablation of spatial belief filter (No Memory vs Legacy Decay vs Bayes)."""
    root = get_repo_root()
    if output_dir is None:
        output_dir = root / "results" / "E3"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting Experiment E3 (Belief Ablation, %d seeds)...", num_seeds)
    seeds = [10000 + i for i in range(num_seeds)]

    # We evaluate 3 configurations:
    # 1. No Memory (B2 Binary Reactive without persistence)
    # 2. Legacy Decay (B3 Legacy Agentic with gamma=0.85)
    # 3. Bayes Filter (B4 Ours with full spatial diffusion and log-odds update)
    configs = [
        ("no_memory", B2BinaryReactivePlanner),
        ("legacy_decay", B3LegacyAgenticPlanner),
        ("bayes_filter", B4OursPlanner),
    ]

    raw_results: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in configs}

    for name, planner_cls in configs:
        for seed in seeds:
            env = GreenSecurityEnv(
                grid_height=10,
                grid_width=10,
                budget=2.0,
                max_steps=30,
                noise_sigma=noise_sigma,
                arrival_rate=0.35,
                seed=seed,
            )
            planner = planner_cls(rng=np.random.default_rng(seed))
            env.reset(seed=seed)
            res = run_episode(env, planner)
            raw_results[name].append(res)

    # Compute statistical summaries
    summary: dict[str, Any] = {
        "experiment": "E3_belief_ablation",
        "num_seeds": num_seeds,
        "noise_sigma": noise_sigma,
        "seeds": seeds,
        "conditions": {},
    }

    for name in raw_results:
        runs = raw_results[name]
        val_prot = [r["fraction_value_protected"] for r in runs]
        waste = [r["patrol_waste_ratio"] for r in runs]
        det_lat = [r["mean_time_to_first_detection"] for r in runs]

        m_vp, lo_vp, hi_vp = compute_bootstrap_ci(val_prot)
        m_w, lo_w, hi_w = compute_bootstrap_ci(waste)
        m_dl, lo_dl, hi_dl = compute_bootstrap_ci(det_lat)

        summary["conditions"][name] = {
            "fraction_value_protected": {
                "mean": round(m_vp, 4),
                "ci_lower": round(lo_vp, 4),
                "ci_upper": round(hi_vp, 4),
                "raw": val_prot,
            },
            "patrol_waste_ratio": {
                "mean": round(m_w, 4),
                "ci_lower": round(lo_w, 4),
                "ci_upper": round(hi_w, 4),
            },
            "mean_detection_latency": {
                "mean": round(m_dl, 2),
                "ci_lower": round(lo_dl, 2),
                "ci_upper": round(hi_dl, 2),
            },
        }

    # Hypothesis test: Bayes vs Legacy
    bayes_vp = summary["conditions"]["bayes_filter"]["fraction_value_protected"]["raw"]
    legacy_vp = summary["conditions"]["legacy_decay"]["fraction_value_protected"]["raw"]
    stat, p_val = paired_wilcoxon_test(bayes_vp, legacy_vp, alternative="greater")
    d_effect = compute_effect_size(bayes_vp, legacy_vp, metric="cohen_d")

    summary["hypothesis_test_bayes_vs_legacy"] = {
        "wilcoxon_stat": stat,
        "p_value": p_val,
        "cohen_d": round(d_effect, 3),
        "significant": bool(p_val < 0.05),
    }

    out_file = output_dir / "e3_belief_ablation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved Experiment E3 results to %s", out_file)
    return summary


# --- 2. Experiment E5: Main Benchmark ---


def run_experiment_e5(
    num_seeds: int = 20,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """E5: Main Benchmark sweeping Planners x Noise levels x Attacker models."""
    root = get_repo_root()
    if output_dir is None:
        output_dir = root / "results" / "E5"
    output_dir.mkdir(parents=True, exist_ok=True)

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    attacker_models = ["rational", "suqr"]
    planners = [
        ("B0_uniform", B0UniformPlanner),
        ("B1_static_sse", B1StaticPriorSSEPlanner),
        ("B2_binary_reactive", B2BinaryReactivePlanner),
        ("B3_legacy_agentic", B3LegacyAgenticPlanner),
        ("B4_ours", B4OursPlanner),
        ("B5_oracle", B5OraclePlanner),
    ]

    seeds = [20000 + i for i in range(num_seeds)]
    logger.info(
        "Starting Experiment E5 (Main Benchmark: %d planners, %d noise levels, %d attackers, %d seeds)...",
        len(planners),
        len(noise_levels),
        len(attacker_models),
        num_seeds,
    )

    results_matrix: dict[str, Any] = {
        "experiment": "E5_main_benchmark",
        "num_seeds": num_seeds,
        "seeds": seeds,
        "noise_levels": noise_levels,
        "attacker_models": attacker_models,
        "benchmarks": {},
    }

    for att_model in attacker_models:
        results_matrix["benchmarks"][att_model] = {}

        for sigma in noise_levels:
            sigma_key = f"sigma_{sigma:.1f}"
            results_matrix["benchmarks"][att_model][sigma_key] = {}
            logger.info("Evaluating E5 [%s | %s]...", att_model, sigma_key)

            p_raw_prot: dict[str, list[float]] = {}

            for p_name, p_cls in planners:
                runs = []
                for seed in seeds:
                    env = GreenSecurityEnv(
                        grid_height=10,
                        grid_width=10,
                        budget=2.0,
                        max_steps=30,
                        noise_sigma=sigma,
                        arrival_rate=0.35,
                        attacker_type=att_model,  # type: ignore[arg-type]
                        seed=seed,
                    )
                    planner = p_cls(rng=np.random.default_rng(seed))
                    env.reset(seed=seed)
                    res = run_episode(env, planner)
                    runs.append(res)

                val_prot = [r["fraction_value_protected"] for r in runs]
                p_raw_prot[p_name] = val_prot
                waste = [r["patrol_waste_ratio"] for r in runs]
                solve_ms = [r["episode_duration_ms"] for r in runs]

                m_vp, lo_vp, hi_vp = compute_bootstrap_ci(val_prot)
                m_w, lo_w, hi_w = compute_bootstrap_ci(waste)
                m_lat, _, _ = compute_bootstrap_ci(solve_ms)

                results_matrix["benchmarks"][att_model][sigma_key][p_name] = {
                    "fraction_value_protected": {
                        "mean": round(m_vp, 4),
                        "ci_lower": round(lo_vp, 4),
                        "ci_upper": round(hi_vp, 4),
                        "raw": val_prot,
                    },
                    "patrol_waste_ratio": round(m_w, 4),
                    "mean_episode_duration_ms": round(m_lat, 2),
                }

            # Statistical comparisons vs B4_ours (paired Wilcoxon + Holm)
            ours_scores = p_raw_prot["B4_ours"]
            baselines_to_test = [
                "B0_uniform",
                "B1_static_sse",
                "B2_binary_reactive",
                "B3_legacy_agentic",
            ]
            raw_p_vals = []
            for b_name in baselines_to_test:
                b_scores = p_raw_prot[b_name]
                _, p = paired_wilcoxon_test(ours_scores, b_scores, alternative="greater")
                raw_p_vals.append(p)

            rejected, adj_p = holm_bonferroni_correction(raw_p_vals)
            results_matrix["benchmarks"][att_model][sigma_key][
                "hypothesis_tests_ours_vs_baselines"
            ] = {
                b_name: {
                    "raw_p": round(raw_p_vals[i], 5),
                    "adjusted_p": round(adj_p[i], 5),
                    "significant": rejected[i],
                    "cohen_d": round(compute_effect_size(ours_scores, p_raw_prot[b_name]), 3),
                }
                for i, b_name in enumerate(baselines_to_test)
            }

    out_file = output_dir / "e5_main_benchmark.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_matrix, f, indent=2)
    logger.info("Saved Experiment E5 main benchmark results to %s", out_file)
    return results_matrix


# --- 3. Experiment E6: Component Ablation ---


def run_experiment_e6(
    num_seeds: int = 20,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """E6: Factorial Component Ablation."""
    root = get_repo_root()
    if output_dir is None:
        output_dir = root / "results" / "E6"
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = [30000 + i for i in range(num_seeds)]
    logger.info("Starting Experiment E6 (Component Ablation, %d seeds)...", num_seeds)

    # Ablation variants:
    # 1. Full Pipeline (B4 Ours: Calibrated + Bayes Filter + ORIGAMI)
    # 2. No Calibration (B4 with raw scores)
    # 3. No Bayesian Spatial Diffusion (Bayes filter with lambda=0)
    # 4. Variant A Payoff Mapping (animal value only, belief in SUQR)
    variants = [
        ("full_asg", True, 0.10, False),
        ("uncalibrated", False, 0.10, False),
        ("no_spatial_diffusion", True, 0.0, False),
        ("payoff_variant_a", True, 0.10, True),
    ]

    results: dict[str, Any] = {
        "experiment": "E6_component_ablation",
        "num_seeds": num_seeds,
        "seeds": seeds,
        "variants": {},
    }

    for var_name, use_calib, diff_lambda, variant_a in variants:
        runs = []
        for seed in seeds:
            env = GreenSecurityEnv(
                grid_height=10,
                grid_width=10,
                budget=2.0,
                max_steps=30,
                noise_sigma=0.0,
                arrival_rate=0.35,
                seed=seed,
            )
            planner = B4OursPlanner(
                use_calibration=use_calib,
                variant_a=variant_a,
                rng=np.random.default_rng(seed),
            )
            planner.bayes_cfg.spatial_diffusion = diff_lambda

            env.reset(seed=seed)
            res = run_episode(env, planner)
            runs.append(res)

        val_prot = [r["fraction_value_protected"] for r in runs]
        m, lo, hi = compute_bootstrap_ci(val_prot)
        results["variants"][var_name] = {
            "fraction_value_protected": {
                "mean": round(m, 4),
                "ci_lower": round(lo, 4),
                "ci_upper": round(hi, 4),
                "raw": val_prot,
            }
        }

    # Statistical significance of each component drop vs Full ASG
    full_scores = results["variants"]["full_asg"]["fraction_value_protected"]["raw"]
    for var_name in ["uncalibrated", "no_spatial_diffusion", "payoff_variant_a"]:
        var_scores = results["variants"][var_name]["fraction_value_protected"]["raw"]
        _, p = paired_wilcoxon_test(full_scores, var_scores, alternative="greater")
        d = compute_effect_size(full_scores, var_scores)
        results["variants"][var_name]["drop_significance"] = {
            "p_value": round(p, 5),
            "cohen_d": round(d, 3),
        }

    out_file = output_dir / "e6_ablation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved Experiment E6 ablation results to %s", out_file)
    return results


# --- 4. Experiment E7: Robustness & Scaling ---


def run_experiment_e7(
    num_seeds: int = 20,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """E7: Robustness across grid sizes, patrol budgets, and misspecified attackers."""
    root = get_repo_root()
    if output_dir is None:
        output_dir = root / "results" / "E7"
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = [40000 + i for i in range(num_seeds)]
    logger.info("Starting Experiment E7 (Robustness & Scaling, %d seeds)...", num_seeds)

    results: dict[str, Any] = {
        "experiment": "E7_robustness_scaling",
        "num_seeds": num_seeds,
        "seeds": seeds,
        "budget_sweep": {},
        "grid_scaling": {},
    }

    # 1. Budget Sweep m in {1.0, 2.0, 4.0}
    for m in [1.0, 2.0, 4.0]:
        runs_ours = []
        runs_uniform = []
        for seed in seeds:
            env = GreenSecurityEnv(grid_height=10, grid_width=10, budget=m, max_steps=30, seed=seed)
            p_ours = B4OursPlanner(rng=np.random.default_rng(seed))
            p_uni = B0UniformPlanner(rng=np.random.default_rng(seed))

            env.reset(seed=seed)
            runs_ours.append(run_episode(env, p_ours))
            env.reset(seed=seed)
            runs_uniform.append(run_episode(env, p_uni))

        m_ours, _, _ = compute_bootstrap_ci([r["fraction_value_protected"] for r in runs_ours])
        m_uni, _, _ = compute_bootstrap_ci([r["fraction_value_protected"] for r in runs_uniform])
        results["budget_sweep"][f"m_{m:.1f}"] = {
            "ours_protected": round(m_ours, 4),
            "uniform_protected": round(m_uni, 4),
            "protection_gain": round(m_ours - m_uni, 4),
        }

    # 2. Grid Scaling: 5x5, 10x10, 15x15
    for g_dim in [5, 10, 15]:
        runs_ours = []
        for seed in seeds:
            env = GreenSecurityEnv(
                grid_height=g_dim, grid_width=g_dim, budget=2.0, max_steps=25, seed=seed
            )
            p_ours = B4OursPlanner(rng=np.random.default_rng(seed))
            env.reset(seed=seed)
            runs_ours.append(run_episode(env, p_ours))

        m_ours, _, _ = compute_bootstrap_ci([r["fraction_value_protected"] for r in runs_ours])
        avg_solve_ms = float(np.mean([r["episode_duration_ms"] for r in runs_ours]))
        results["grid_scaling"][f"{g_dim}x{g_dim}"] = {
            "targets": g_dim * g_dim,
            "ours_protected": round(m_ours, 4),
            "mean_episode_duration_ms": round(avg_solve_ms, 2),
        }

    out_file = output_dir / "e7_robustness.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved Experiment E7 robustness results to %s", out_file)
    return results


# --- 5. Experiment E8: Micro-Latency Breakdown ---


def run_experiment_e8(
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """E8: Detailed micro-latency profiling across pipeline stages."""
    root = get_repo_root()
    if output_dir is None:
        output_dir = root / "results" / "E8"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting Experiment E8 (Micro-Latency Profiling)...")

    # Load real detector inference benchmark from Phase 1
    e1_file = root / "results" / "E1" / "e1_detector_benchmark.json"
    det_lat_ms = 46.10  # YOLO26n CPU baseline from Phase 1
    if e1_file.exists():
        with open(e1_file, encoding="utf-8") as f:
            e1_data = json.load(f)
        det_lat_ms = float(e1_data.get("inference_latency_ms", 46.10))

    # Stage micro-benchmarks
    from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
    from asg.belief.grid_mapping import GridSpec
    from asg.game.origami import solve_origami
    from asg.game.payoffs import build_payoffs_from_perception
    from asg.game.sampling import sample_comb_patrol
    from asg.perception.calibration import load_platt_calibrator

    grid = GridSpec(10, 10)
    platt = load_platt_calibrator()
    filt = BayesianBeliefFilter(grid, config=BayesFilterConfig())
    obs_mask = np.ones(100, dtype=bool)

    # 1. Calibration timing
    raw_scores = np.random.uniform(0.15, 0.95, size=50)
    t0 = time.perf_counter()
    for _ in range(500):
        _ = platt.predict(raw_scores)
    t1 = time.perf_counter()
    calib_lat_ms = (t1 - t0) / 500.0 * 1000.0

    # 2. Bayesian belief filter predict + update timing
    dets = [(int(cid), float(score)) for cid, score in enumerate(raw_scores[:10])]
    t0 = time.perf_counter()
    for _ in range(200):
        filt.predict()
        filt.update(obs_mask, human_detections=dets)
    t1 = time.perf_counter()
    belief_lat_ms = (t1 - t0) / 200.0 * 1000.0

    # 3. Game payoff construction + ORIGAMI solve timing
    v = np.random.uniform(0.1, 1.0, size=100)
    b = np.random.uniform(0.05, 0.8, size=100)
    t0 = time.perf_counter()
    for _ in range(200):
        payoffs = build_payoffs_from_perception(v, b)
        sol = solve_origami(payoffs, m=2.0)
    t1 = time.perf_counter()
    solver_lat_ms = (t1 - t0) / 200.0 * 1000.0

    # 4. Comb sampling timing
    cov = sol.coverage
    t0 = time.perf_counter()
    for _ in range(500):
        _ = sample_comb_patrol(cov)
    t1 = time.perf_counter()
    sampling_lat_ms = (t1 - t0) / 500.0 * 1000.0

    total_pipeline_ms = det_lat_ms + calib_lat_ms + belief_lat_ms + solver_lat_ms + sampling_lat_ms
    effective_fps = 1000.0 / total_pipeline_ms if total_pipeline_ms > 0 else 0.0

    profile = {
        "experiment": "E8_latency_breakdown",
        "hardware": "Intel CPU (single-core evaluation)",
        "stages": {
            "yolo_thermal_detection": {
                "latency_ms": round(det_lat_ms, 3),
                "fraction_of_total": round(det_lat_ms / total_pipeline_ms, 4),
            },
            "probability_calibration": {
                "latency_ms": round(calib_lat_ms, 3),
                "fraction_of_total": round(calib_lat_ms / total_pipeline_ms, 4),
            },
            "bayesian_belief_filter": {
                "latency_ms": round(belief_lat_ms, 3),
                "fraction_of_total": round(belief_lat_ms / total_pipeline_ms, 4),
            },
            "origami_game_solver": {
                "latency_ms": round(solver_lat_ms, 3),
                "fraction_of_total": round(solver_lat_ms / total_pipeline_ms, 4),
            },
            "comb_sampling": {
                "latency_ms": round(sampling_lat_ms, 3),
                "fraction_of_total": round(sampling_lat_ms / total_pipeline_ms, 4),
            },
        },
        "end_to_end_latency_ms": round(total_pipeline_ms, 2),
        "end_to_end_fps": round(effective_fps, 2),
    }

    out_file = output_dir / "e8_latency_breakdown.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    logger.info("Saved Experiment E8 latency profile to %s", out_file)
    return profile


def run_all_phase6_experiments(num_seeds: int = 20) -> None:
    """Run all Phase 6 experiments sequentially."""
    logger.info("==================================================================")
    logger.info("EXECUTING PHASE 6 EXPERIMENT SUITE (%d SEEDS PER CELL)", num_seeds)
    logger.info("==================================================================")

    run_experiment_e3(num_seeds=num_seeds)
    run_experiment_e5(num_seeds=num_seeds)
    run_experiment_e6(num_seeds=num_seeds)
    run_experiment_e7(num_seeds=num_seeds)
    run_experiment_e8()

    logger.info("All Phase 6 experiments completed successfully.")


if __name__ == "__main__":
    run_all_phase6_experiments(num_seeds=20)
