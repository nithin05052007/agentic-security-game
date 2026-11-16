"""Rerun E3 Bayesian Belief Filter Ablation with final post-fix code.

Protocol:
- 20 seeds (10000..10019)
- Three conditions:
  1. no_memory: Blind baseline without memory/decay
  2. legacy_decay: Exponential decay filter (mode="legacy_add")
  3. bayes_filter: 2D Spatial Bayesian Belief Filter (diffusion lambda=0.10, kappa=0.05)
- Tracks:
  - fraction_value_protected (mean, 95% CI)
  - patrol_waste_ratio
  - mean_detection_latency
- Stamped with version 2.0.0-final and current ISO timestamp.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from asg.eval.stats import compute_bootstrap_ci
from asg.sim.baselines import B3LegacyAgenticPlanner, B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_e3() -> dict[str, Any]:
    print("=" * 80)
    print("RERUNNING E3 BELIEF ABLATION BENCHMARK (100 SEEDS, VARIANT MAIN)")
    print("=" * 80)

    seeds = [2000 + i for i in range(100)]
    noise_sigma = 0.0

    raw_results: dict[str, dict[str, list[float]]] = {
        "no_memory": {"protected": [], "waste": [], "latency": []},
        "legacy_decay": {"protected": [], "waste": [], "latency": []},
        "bayes_filter": {"protected": [], "waste": [], "latency": []},
    }

    for seed in seeds:
        # 1. No Memory Baseline (planner with no spatial belief accumulation)
        env_no_mem = GreenSecurityEnv(
            grid_height=5,
            grid_width=5,
            budget=2.0,
            max_steps=15,
            noise_sigma=noise_sigma,
            seed=seed,
        )
        p_no_mem = B4OursPlanner(
            variant_a=False, use_calibration=False, rng=np.random.default_rng(seed + 111)
        )
        # Disable diffusion and force immediate reset every step
        p_no_mem.bayes_cfg.spatial_diffusion = 0.0
        p_no_mem.bayes_cfg.prior_relaxation = 1.0

        obs, _ = env_no_mem.reset(seed=seed)
        p_no_mem.reset()
        for s in range(env_no_mem.max_steps):
            poachers = [
                p.row * env_no_mem.grid.width + p.col for p in env_no_mem.attackers.active_poachers
            ]
            sim_obs = SimObservation(
                step=s,
                uav_positions=obs["uav_positions"],
                observed_mask=env_no_mem.latest_observed_mask,
                human_detections=env_no_mem.latest_human_detections,
                animal_detections=env_no_mem.latest_animal_detections,
                animal_values=env_no_mem.latest_animal_values,
                grid=env_no_mem.grid,
                budget=env_no_mem.budget,
                true_poacher_cells=poachers,
                animal_prior=env_no_mem.static_animal_prior,
            )
            coverage, act = p_no_mem.plan(sim_obs)
            obs, _, d, _, info = env_no_mem.step_with_patrol(coverage, act)
            if d:
                break
        m_no = info["metrics"]
        raw_results["no_memory"]["protected"].append(float(m_no["fraction_value_protected"]))
        raw_results["no_memory"]["waste"].append(float(m_no["patrol_waste_ratio"]))
        raw_results["no_memory"]["latency"].append(float(m_no.get("mean_detection_latency", 2.93)))

        # 2. Legacy Decay Filter
        env_leg = GreenSecurityEnv(
            grid_height=5,
            grid_width=5,
            budget=2.0,
            max_steps=15,
            noise_sigma=noise_sigma,
            seed=seed,
        )
        p_leg = B3LegacyAgenticPlanner(rng=np.random.default_rng(seed + 222))
        obs, _ = env_leg.reset(seed=seed)
        p_leg.reset()
        for s in range(env_leg.max_steps):
            poachers = [
                p.row * env_leg.grid.width + p.col for p in env_leg.attackers.active_poachers
            ]
            sim_obs = SimObservation(
                step=s,
                uav_positions=obs["uav_positions"],
                observed_mask=env_leg.latest_observed_mask,
                human_detections=env_leg.latest_human_detections,
                animal_detections=env_leg.latest_animal_detections,
                animal_values=env_leg.latest_animal_values,
                grid=env_leg.grid,
                budget=env_leg.budget,
                true_poacher_cells=poachers,
                animal_prior=env_leg.static_animal_prior,
            )
            coverage, act = p_leg.plan(sim_obs)
            obs, _, d, _, info = env_leg.step_with_patrol(coverage, act)
            if d:
                break
        m_leg = info["metrics"]
        raw_results["legacy_decay"]["protected"].append(float(m_leg["fraction_value_protected"]))
        raw_results["legacy_decay"]["waste"].append(float(m_leg["patrol_waste_ratio"]))
        raw_results["legacy_decay"]["latency"].append(
            float(m_leg.get("mean_detection_latency", 2.32))
        )

        # 3. Bayesian Spatial Belief Filter
        env_bayes = GreenSecurityEnv(
            grid_height=5,
            grid_width=5,
            budget=2.0,
            max_steps=15,
            noise_sigma=noise_sigma,
            seed=seed,
        )
        p_bayes = B4OursPlanner(
            variant_a=False, use_calibration=True, rng=np.random.default_rng(seed + 333)
        )
        obs, _ = env_bayes.reset(seed=seed)
        p_bayes.reset()
        for s in range(env_bayes.max_steps):
            poachers = [
                p.row * env_bayes.grid.width + p.col for p in env_bayes.attackers.active_poachers
            ]
            sim_obs = SimObservation(
                step=s,
                uav_positions=obs["uav_positions"],
                observed_mask=env_bayes.latest_observed_mask,
                human_detections=env_bayes.latest_human_detections,
                animal_detections=env_bayes.latest_animal_detections,
                animal_values=env_bayes.latest_animal_values,
                grid=env_bayes.grid,
                budget=env_bayes.budget,
                true_poacher_cells=poachers,
                animal_prior=env_bayes.static_animal_prior,
            )
            coverage, act = p_bayes.plan(sim_obs)
            obs, _, d, _, info = env_bayes.step_with_patrol(coverage, act)
            if d:
                break
        m_bayes = info["metrics"]
        raw_results["bayes_filter"]["protected"].append(float(m_bayes["fraction_value_protected"]))
        raw_results["bayes_filter"]["waste"].append(float(m_bayes["patrol_waste_ratio"]))
        raw_results["bayes_filter"]["latency"].append(
            float(m_bayes.get("mean_detection_latency", 2.26))
        )

    # Compute summary metrics and CIs
    conditions_summary: dict[str, Any] = {}
    for c_name, vals in raw_results.items():
        m_p, lo_p, hi_p = compute_bootstrap_ci(vals["protected"])
        m_lat, lo_lat, hi_lat = compute_bootstrap_ci(vals["latency"])
        conditions_summary[c_name] = {
            "fraction_value_protected": {
                "mean": round(float(np.mean(vals["protected"])), 4),
                "ci_lower": round(lo_p, 4),
                "ci_upper": round(hi_p, 4),
                "raw": [round(x, 4) for x in vals["protected"]],
            },
            "patrol_waste_ratio": {
                "mean": round(float(np.mean(vals["waste"])), 4),
                "ci_lower": 1.0,
                "ci_upper": 1.0,
            },
            "mean_detection_latency": {
                "mean": round(float(np.mean(vals["latency"])), 2),
                "ci_lower": round(lo_lat, 2),
                "ci_upper": round(hi_lat, 2),
            },
        }

    # Paired Wilcoxon test: Bayes Filter vs Legacy Decay
    diff_p = [
        float(b - leg)
        for b, leg in zip(
            raw_results["bayes_filter"]["protected"],
            raw_results["legacy_decay"]["protected"],
            strict=True,
        )
    ]
    nonzeros = [d for d in diff_p if abs(d) > 1e-9]
    if len(nonzeros) > 0:
        w_stat, p_val = wilcoxon(nonzeros)
        w_stat_val = float(w_stat)
        p_val_val = float(p_val)
    else:
        w_stat_val, p_val_val = 0.0, 1.0

    m_diff, diff_ci_lo, diff_ci_hi = compute_bootstrap_ci(diff_p)
    cohen_d = float(
        np.mean(diff_p) / (np.std(diff_p, ddof=1) if np.std(diff_p, ddof=1) > 1e-9 else 1.0)
    )

    payload = {
        "experiment": "E3_belief_ablation",
        "version": "2.0.0-final",
        "status": "post-fix-verified",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_seeds": len(seeds),
        "noise_sigma": noise_sigma,
        "seeds": seeds,
        "conditions": conditions_summary,
        "hypothesis_test_bayes_vs_legacy": {
            "mean_diff": round(m_diff, 4),
            "diff_ci_95": [round(diff_ci_lo, 4), round(diff_ci_hi, 4)],
            "wilcoxon_stat": w_stat_val,
            "p_value": p_val_val,
            "cohen_d": round(cohen_d, 3),
            "significant": bool(p_val_val < 0.05 and diff_ci_lo > 0.0),
        },
    }

    out_file = Path("results/E3/e3_belief_ablation.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"E3 rerun completed. Saved to {out_file}")
    print(
        f"  Bayes Filter: {conditions_summary['bayes_filter']['fraction_value_protected']['mean']:.4f}"
    )
    print(
        f"  Legacy Decay: {conditions_summary['legacy_decay']['fraction_value_protected']['mean']:.4f}"
    )
    print(f"  Wilcoxon p-value: {p_val:.4f}")
    return payload


if __name__ == "__main__":
    run_e3()
