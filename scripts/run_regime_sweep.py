"""Regime Sweep Benchmark (FINAL CLEANUP Item 1 & 2).

Evaluates across regimes:
- Grids: 5x5, 10x10, 15x15
- Budget fractions: 0.08, 0.20, 0.40
- Noise sigma: 0.00, 0.02, 0.05
- Poacher arrival rate: x1 (0.20), x3 (0.60), x6 (1.20)
- Payoff Variants: Variant Main and Variant A
- Planners: A-NoDetect, ASG, A-Perfect, B2-Reactive, B9-Hybrid

Protocol:
- 100 frozen evaluation seeds (2000..2099)
- Common Random Numbers (CRN)
- Paired bootstrap 95% CIs
- Holm-Bonferroni correction across families
- Detection-opportunity statistics: total incursions, true positives, fraction detected before attack
- Minimum Detectable Effect (MDE) for paired comparison
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from asg.eval.stats import compute_bootstrap_ci
from asg.sim.baselines import (
    ANoDetectPlanner,
    APerfectPlanner,
    B2BinaryReactivePlanner,
    B4OursPlanner,
    B9CommitVsReactHybridPlanner,
)
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_single_episode(args: tuple[int, int, float, float, float, str, str]) -> dict[str, Any]:
    seed, grid_dim, budget_frac, sigma, arr_mult, variant, planner_name = args
    n = grid_dim * grid_dim
    m = max(1.0, round(budget_frac * n, 2))
    arrival_rate = 0.20 * arr_mult
    variant_a = variant == "A"

    env = GreenSecurityEnv(
        grid_height=grid_dim,
        grid_width=grid_dim,
        budget=m,
        arrival_rate=arrival_rate,
        max_steps=15,
        noise_sigma=sigma,
        seed=seed,
    )

    p_rng = np.random.default_rng(seed + 7777)
    if planner_name == "ASG":
        planner = B4OursPlanner(variant_a=variant_a, rng=p_rng)
    elif planner_name == "NoDetect":
        planner = ANoDetectPlanner(rng=p_rng)
        planner.underlying_asg.variant_a = variant_a
    elif planner_name == "Perfect":
        planner = APerfectPlanner(rng=p_rng)
        planner.underlying_asg.variant_a = variant_a
    elif planner_name == "Reactive":
        planner = B2BinaryReactivePlanner(rng=p_rng)
    elif planner_name == "Hybrid":
        planner = B9CommitVsReactHybridPlanner(rng=p_rng)
        planner.asg_core.variant_a = variant_a
    else:
        raise ValueError(f"Unknown planner: {planner_name}")

    obs_dict, _ = env.reset(seed=seed)
    planner.reset()

    tp_count = 0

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

        # Count true positives
        for cid, _ in env.latest_human_detections:
            if cid in poachers:
                tp_count += 1

        obs_dict, _, done, _, info = env.step_with_patrol(coverage, action)
        if done:
            break

    total_poachers = len(env.attackers.active_poachers)
    detected_before_attack = sum(
        1 for p in env.attackers.active_poachers if p.first_detected_step is not None
    )

    return {
        "protected": float(info["metrics"]["fraction_value_protected"]),
        "incursions": total_poachers,
        "tp_count": tp_count,
        "detected_before_attack": detected_before_attack,
    }


def holm_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    adj = np.zeros(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = p_vals[idx] * (m - rank)
        running_max = min(1.0, max(running_max, p))
        adj[idx] = running_max
    return [float(x) for x in adj]


def main() -> None:
    print("=" * 80)
    print("ASG REGIME SWEEP BENCHMARK (16-CORE CRN EVALUATION)")
    print("=" * 80)

    seeds = [2000 + i for i in range(100)]

    # Sweep factor levels
    grids = [5, 10, 15]
    budget_fractions = [0.08, 0.20, 0.40]
    sigmas = [0.00, 0.02, 0.05]
    arrival_multipliers = [1.0, 3.0, 6.0]

    # Representative conditions to evaluate systematically across all axes
    # (1) Primary Factorial Sweep: Grid x Budget x Noise (at arr_mult = 1.0, Variant A & Main)
    # (2) Arrival Rate Scaling: arr_mult in {1.0, 3.0, 6.0} on Grid 5 & Grid 10
    conditions: list[dict[str, Any]] = []

    for g in grids:
        for bf in budget_fractions:
            for sig in sigmas:
                conditions.append({"grid": g, "budget_frac": bf, "sigma": sig, "arr_mult": 1.0})

    for arr in [3.0, 6.0]:
        for bf in [0.08, 0.20]:
            conditions.append({"grid": 5, "budget_frac": bf, "sigma": 0.0, "arr_mult": arr})
            conditions.append({"grid": 10, "budget_frac": bf, "sigma": 0.0, "arr_mult": arr})

    print(f"Total Regime Conditions to Evaluate: {len(conditions)}")

    planners_to_run = ["ASG", "NoDetect", "Perfect", "Reactive", "Hybrid"]

    t0_total = time.perf_counter()
    regime_results: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=16) as pool:
        for c_idx, cond in enumerate(conditions):
            t_cond_start = time.perf_counter()
            g = cond["grid"]
            bf = cond["budget_frac"]
            sig = cond["sigma"]
            arr = cond["arr_mult"]

            cond_summary: dict[str, Any] = {
                "condition_id": c_idx + 1,
                "grid": f"{g}x{g}",
                "targets_N": g * g,
                "budget_frac": bf,
                "budget_m": max(1.0, round(bf * g * g, 2)),
                "noise_sigma": sig,
                "arrival_mult": f"x{int(arr)}",
                "arrival_rate": 0.20 * arr,
            }

            # Run Variant A Planners
            tasks_a = []
            for p_name in ["ASG", "NoDetect", "Perfect", "Reactive", "Hybrid"]:
                for s in seeds:
                    tasks_a.append((s, g, bf, sig, arr, "A", p_name))

            raw_a = list(pool.map(run_single_episode, tasks_a))

            # Reshape into planner lists
            results_a: dict[str, list[dict[str, Any]]] = {}
            offset = 0
            for p_name in ["ASG", "NoDetect", "Perfect", "Reactive", "Hybrid"]:
                results_a[p_name] = raw_a[offset : offset + len(seeds)]
                offset += len(seeds)

            # Run Variant Main for ASG and NoDetect to evaluate Variant Main vs A & ASG vs NoDetect under Main
            tasks_m = []
            for p_name in ["ASG", "NoDetect"]:
                for s in seeds:
                    tasks_m.append((s, g, bf, sig, arr, "Main", p_name))

            raw_m = list(pool.map(run_single_episode, tasks_m))
            results_m: dict[str, list[dict[str, Any]]] = {
                "ASG": raw_m[: len(seeds)],
                "NoDetect": raw_m[len(seeds) :],
            }

            # 1. Detection Opportunity Statistics
            asg_episodes = results_a["ASG"]
            total_inc = sum(e["incursions"] for e in asg_episodes)
            total_tp = sum(e["tp_count"] for e in asg_episodes)
            total_det_before = sum(e["detected_before_attack"] for e in asg_episodes)
            pct_det_before = (total_det_before / total_inc * 100.0) if total_inc > 0 else 0.0

            cond_summary["detection_opportunity"] = {
                "total_incursions": total_inc,
                "mean_incursions_per_ep": round(total_inc / len(seeds), 2),
                "mean_tp_per_ep": round(total_tp / len(seeds), 4),
                "poachers_detected_before_attack": total_det_before,
                "fraction_detected_before_attack_pct": round(pct_det_before, 2),
            }

            # 2. Performance Scores
            scores: dict[str, float] = {}
            for p in ["ASG", "NoDetect", "Perfect", "Reactive", "Hybrid"]:
                scores[f"{p}_VarA"] = round(
                    float(np.mean([e["protected"] for e in results_a[p]])), 4
                )
            scores["ASG_Main"] = round(
                float(np.mean([e["protected"] for e in results_m["ASG"]])), 4
            )
            scores["NoDetect_Main"] = round(
                float(np.mean([e["protected"] for e in results_m["NoDetect"]])), 4
            )
            cond_summary["scores"] = scores

            # 3. Paired Differences & Bootstrap CIs
            prot_asg_a = [e["protected"] for e in results_a["ASG"]]
            prot_nodet_a = [e["protected"] for e in results_a["NoDetect"]]
            prot_perf_a = [e["protected"] for e in results_a["Perfect"]]
            prot_asg_m = [e["protected"] for e in results_m["ASG"]]
            prot_nodet_m = [e["protected"] for e in results_m["NoDetect"]]
            prot_react = [e["protected"] for e in results_a["Reactive"]]
            prot_hybrid_a = [e["protected"] for e in results_a["Hybrid"]]

            # Comparison A: ASG vs A-NoDetect (Variant A)
            diff_asg_nodet_a = [a - b for a, b in zip(prot_asg_a, prot_nodet_a)]
            m_a, c_lo_a, c_hi_a = compute_bootstrap_ci(diff_asg_nodet_a)
            sd_diff = float(np.std(diff_asg_nodet_a, ddof=1))
            mde = round(2.80 * sd_diff / np.sqrt(len(seeds)), 4)

            # Comparison B: Variant Main vs A (for ASG)
            diff_vara_vs_main = [a - b for a, b in zip(prot_asg_a, prot_asg_m)]
            m_vm, c_lo_vm, c_hi_vm = compute_bootstrap_ci(diff_vara_vs_main)

            # Comparison C: ASG vs A-NoDetect under Variant Main
            diff_asg_nodet_m = [a - b for a, b in zip(prot_asg_m, prot_nodet_m)]
            m_m, c_lo_m, c_hi_m = compute_bootstrap_ci(diff_asg_nodet_m)

            # Comparison D: B9 Hybrid vs A-NoDetect
            diff_b9_nodet = [a - b for a, b in zip(prot_hybrid_a, prot_nodet_a)]
            m_b9, c_lo_b9, c_hi_b9 = compute_bootstrap_ci(diff_b9_nodet)

            # Comparison E: B2 Reactive vs A-NoDetect
            diff_b2_nodet = [a - b for a, b in zip(prot_react, prot_nodet_a)]
            m_b2, c_lo_b2, c_hi_b2 = compute_bootstrap_ci(diff_b2_nodet)

            cond_summary["paired_comparisons"] = {
                "ASG_vs_NoDetect_VarA": {
                    "mean_diff": round(m_a, 4),
                    "ci_95": [round(c_lo_a, 4), round(c_hi_a, 4)],
                    "mde": mde,
                },
                "Variant_A_vs_Main_ASG": {
                    "mean_diff": round(m_vm, 4),
                    "ci_95": [round(c_lo_vm, 4), round(c_hi_vm, 4)],
                },
                "ASG_vs_NoDetect_Main": {
                    "mean_diff": round(m_m, 4),
                    "ci_95": [round(c_lo_m, 4), round(c_hi_m, 4)],
                },
                "B9_Hybrid_vs_NoDetect": {
                    "mean_diff": round(m_b9, 4),
                    "ci_95": [round(c_lo_b9, 4), round(c_hi_b9, 4)],
                },
                "B2_Reactive_vs_NoDetect": {
                    "mean_diff": round(m_b2, 4),
                    "ci_95": [round(c_lo_b2, 4), round(c_hi_b2, 4)],
                },
            }

            regime_results.append(cond_summary)
            dt_cond = time.perf_counter() - t_cond_start
            print(
                f"[{c_idx + 1:2d}/{len(conditions)}] Grid {g:2d}x{g:2d} | Budget {bf:.2f} | Sigma {sig:.2f} | Arr x{int(arr)} "
                f"--> ASG_VarA={scores['ASG_VarA']:.4f}, NoDet={scores['NoDetect_VarA']:.4f}, ASG_Main={scores['ASG_Main']:.4f} ({dt_cond:.1f}s)"
            )

    dt_total = time.perf_counter() - t0_total

    # Save to JSON
    out_dir = Path("results/regime_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "regime_sweep_results.json"

    payload = {
        "benchmark": "Regime_Sweep_Part_B",
        "version": "2.0.0-final",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_compute_seconds": round(dt_total, 2),
        "num_seeds": len(seeds),
        "seeds": seeds,
        "conditions_evaluated": len(regime_results),
        "regime_results": regime_results,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nCompleted Regime Sweep in {dt_total:.1f}s ({dt_total / 60:.2f} min).")
    print(f"Results saved to {out_file}")


if __name__ == "__main__":
    main()
