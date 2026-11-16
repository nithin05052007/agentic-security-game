"""Variant Main Decisive Benchmark across all 35 regime conditions (FINAL Item 1, 2, 4).

Evaluates under Variant Main:
- Planners: A-NoDetect, ASG, A-Perfect
- 100 frozen evaluation seeds (2000..2099)
- Common Random Numbers (CRN)
- Step-by-step L1 coverage difference tracking
- Count of steps where coverage differed (L1 > 1e-5)
- Paired differences: (ASG - NoDetect) and (A-Perfect - NoDetect)
- 95% bootstrap CIs and Holm-adjusted Wilcoxon p-values across all 35 conditions
- MDE computed as CI half-width: (ci_hi - ci_lo) / 2
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from asg.eval.stats import compute_bootstrap_ci
from asg.sim.baselines import ANoDetectPlanner, APerfectPlanner, B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_episode_with_coverage(args: tuple[int, int, float, float, float, str]) -> dict[str, Any]:
    seed, grid_dim, budget_frac, sigma, arr_mult, planner_name = args
    n = grid_dim * grid_dim
    m = max(1.0, round(budget_frac * n, 2))
    arrival_rate = 0.20 * arr_mult

    env = GreenSecurityEnv(
        grid_height=grid_dim,
        grid_width=grid_dim,
        budget=m,
        arrival_rate=arrival_rate,
        max_steps=15,
        noise_sigma=sigma,
        seed=seed,
    )

    p_rng = np.random.default_rng(seed + 8888)
    if planner_name == "ASG":
        planner = B4OursPlanner(variant_a=False, rng=p_rng)
    elif planner_name == "NoDetect":
        planner = ANoDetectPlanner(rng=p_rng)
        planner.underlying_asg.variant_a = False
    elif planner_name == "Perfect":
        planner = APerfectPlanner(rng=p_rng)
        planner.underlying_asg.variant_a = False
    else:
        raise ValueError(f"Unknown planner: {planner_name}")

    obs_dict, _ = env.reset(seed=seed)
    planner.reset()

    coverages: list[np.ndarray] = []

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
        coverages.append(coverage.copy())

        obs_dict, _, done, _, info = env.step_with_patrol(coverage, action)
        if done:
            break

    return {
        "protected": float(info["metrics"]["fraction_value_protected"]),
        "coverages": coverages,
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
    print("RUNNING VARIANT MAIN AUDIT & COVERAGE BENCHMARK (16 CORES, 35 CONDITIONS)")
    print("=" * 80)

    seeds = [2000 + i for i in range(100)]
    grids = [5, 10, 15]
    budget_fractions = [0.08, 0.20, 0.40]
    sigmas = [0.00, 0.02, 0.05]

    conditions: list[dict[str, Any]] = []
    for g in grids:
        for bf in budget_fractions:
            for sig in sigmas:
                conditions.append({"grid": g, "budget_frac": bf, "sigma": sig, "arr_mult": 1.0})

    for arr in [3.0, 6.0]:
        for bf in [0.08, 0.20]:
            conditions.append({"grid": 5, "budget_frac": bf, "sigma": 0.0, "arr_mult": arr})
            conditions.append({"grid": 10, "budget_frac": bf, "sigma": 0.0, "arr_mult": arr})

    print(f"Total Conditions to Evaluate: {len(conditions)}")

    raw_results_per_cond: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    with ProcessPoolExecutor(max_workers=16) as pool:
        for c_idx, cond in enumerate(conditions):
            t0 = time.perf_counter()
            g = cond["grid"]
            bf = cond["budget_frac"]
            sig = cond["sigma"]
            arr = cond["arr_mult"]
            n = g * g
            m = max(1.0, round(bf * n, 2))

            # Tasks for NoDetect, ASG, Perfect
            tasks_nodet = [(s, g, bf, sig, arr, "NoDetect") for s in seeds]
            tasks_asg = [(s, g, bf, sig, arr, "ASG") for s in seeds]
            tasks_perf = [(s, g, bf, sig, arr, "Perfect") for s in seeds]

            res_nodet = list(pool.map(run_episode_with_coverage, tasks_nodet))
            res_asg = list(pool.map(run_episode_with_coverage, tasks_asg))
            res_perf = list(pool.map(run_episode_with_coverage, tasks_perf))

            # Scores
            prot_nodet = [r["protected"] for r in res_nodet]
            prot_asg = [r["protected"] for r in res_asg]
            prot_perf = [r["protected"] for r in res_perf]

            # 1. Paired difference: ASG - NoDetect
            diff_asg = [a - b for a, b in zip(prot_asg, prot_nodet, strict=True)]
            m_asg, lo_asg, hi_asg = compute_bootstrap_ci(diff_asg)
            mde_asg = round((hi_asg - lo_asg) / 2.0, 4)

            # 2. Paired difference: Perfect - NoDetect
            diff_perf = [p - b for p, b in zip(prot_perf, prot_nodet, strict=True)]
            m_perf, lo_perf, hi_perf = compute_bootstrap_ci(diff_perf)
            mde_perf = round((hi_perf - lo_perf) / 2.0, 4)

            # Coverage L1 distance and differing step counts
            total_steps = 0
            steps_differ_asg = 0
            steps_differ_perf = 0
            sum_l1_asg = 0.0
            sum_l1_perf = 0.0

            for i in range(len(seeds)):
                covs_nodet = res_nodet[i]["coverages"]
                covs_asg = res_asg[i]["coverages"]
                covs_perf = res_perf[i]["coverages"]

                n_steps = min(len(covs_nodet), len(covs_asg), len(covs_perf))
                for st in range(n_steps):
                    total_steps += 1
                    l1_a = float(np.sum(np.abs(covs_asg[st] - covs_nodet[st])))
                    l1_p = float(np.sum(np.abs(covs_perf[st] - covs_nodet[st])))

                    sum_l1_asg += l1_a
                    sum_l1_perf += l1_p

                    if l1_a > 1e-5:
                        steps_differ_asg += 1
                    if l1_p > 1e-5:
                        steps_differ_perf += 1

            mean_l1_asg = round(sum_l1_asg / max(1, total_steps), 6)
            mean_l1_perf = round(sum_l1_perf / max(1, total_steps), 6)

            # Wilcoxon tests
            nonzero_asg = [d for d in diff_asg if abs(d) > 1e-9]
            if len(nonzero_asg) > 0:
                _, p_asg = wilcoxon(nonzero_asg)
                p_asg_val = float(p_asg)
            else:
                p_asg_val = 1.0

            nonzero_perf = [d for d in diff_perf if abs(d) > 1e-9]
            if len(nonzero_perf) > 0:
                _, p_perf = wilcoxon(nonzero_perf)
                p_perf_val = float(p_perf)
            else:
                p_perf_val = 1.0

            dt = time.perf_counter() - t0
            cond_record = {
                "condition_id": c_idx + 1,
                "grid": f"{g}x{g}",
                "targets_N": n,
                "budget_m": m,
                "coverage_fraction": round(m / n, 4),
                "noise_sigma": sig,
                "arrival_mult": f"x{int(arr)}",
                "scores": {
                    "NoDetect_Main": round(float(np.mean(prot_nodet)), 4),
                    "ASG_Main": round(float(np.mean(prot_asg)), 4),
                    "Perfect_Main": round(float(np.mean(prot_perf)), 4),
                },
                "asg_minus_nodetect": {
                    "mean_diff": round(m_asg, 4),
                    "ci_95": [round(lo_asg, 4), round(hi_asg, 4)],
                    "mde_ci_half_width": mde_asg,
                    "wilcoxon_p_raw": round(p_asg_val, 6),
                    "mean_l1_coverage_diff": mean_l1_asg,
                    "steps_differ_count": steps_differ_asg,
                    "total_steps": total_steps,
                    "steps_differ_fraction_pct": round(
                        steps_differ_asg / max(1, total_steps) * 100, 2
                    ),
                },
                "perfect_minus_nodetect": {
                    "mean_diff": round(m_perf, 4),
                    "ci_95": [round(lo_perf, 4), round(hi_perf, 4)],
                    "mde_ci_half_width": mde_perf,
                    "wilcoxon_p_raw": round(p_perf_val, 6),
                    "mean_l1_coverage_diff": mean_l1_perf,
                    "steps_differ_count": steps_differ_perf,
                    "total_steps": total_steps,
                    "steps_differ_fraction_pct": round(
                        steps_differ_perf / max(1, total_steps) * 100, 2
                    ),
                },
            }
            raw_results_per_cond.append(cond_record)
            print(
                f"[{c_idx + 1:2d}/35] {g}x{g} m={m:4.1f} sig={sig:.2f} arr=x{int(arr)} | "
                f"NoDet={cond_record['scores']['NoDetect_Main']:.4f}, ASG={cond_record['scores']['ASG_Main']:.4f}, Perf={cond_record['scores']['Perfect_Main']:.4f} | "
                f"L1(ASG)={mean_l1_asg:.4f} diff_steps={steps_differ_asg}/{total_steps} ({dt:.1f}s)"
            )

    dt_total = time.perf_counter() - t0_all

    # Holm-Bonferroni correction over the whole family of 35 conditions
    p_asg_all = [c["asg_minus_nodetect"]["wilcoxon_p_raw"] for c in raw_results_per_cond]
    p_perf_all = [c["perfect_minus_nodetect"]["wilcoxon_p_raw"] for c in raw_results_per_cond]

    p_asg_holm = holm_adjust(p_asg_all)
    p_perf_holm = holm_adjust(p_perf_all)

    for i in range(len(raw_results_per_cond)):
        raw_results_per_cond[i]["asg_minus_nodetect"]["holm_p_adjusted"] = round(p_asg_holm[i], 6)
        raw_results_per_cond[i]["asg_minus_nodetect"]["significant"] = bool(
            p_asg_holm[i] < 0.05 and raw_results_per_cond[i]["asg_minus_nodetect"]["ci_95"][0] > 0
        )

        raw_results_per_cond[i]["perfect_minus_nodetect"]["holm_p_adjusted"] = round(
            p_perf_holm[i], 6
        )
        raw_results_per_cond[i]["perfect_minus_nodetect"]["significant"] = bool(
            p_perf_holm[i] < 0.05
            and raw_results_per_cond[i]["perfect_minus_nodetect"]["ci_95"][0] > 0
        )

    out_file = Path("results/regime_sweep/variant_main_decisive_sweep.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "benchmark": "Variant_Main_Decisive_Audit",
        "version": "2.0.0-final",
        "status": "post-fix-verified",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_compute_seconds": round(dt_total, 2),
        "num_conditions": len(raw_results_per_cond),
        "holm_scope": "Whole family of 35 conditions simultaneously adjusted",
        "note_on_variant_a": "Under Variant A, ASG vs NoDetect and Perfect vs NoDetect are identical by construction (Delta = 0.0000, L1 = 0.0).",
        "conditions": raw_results_per_cond,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nVariant Main audit complete in {dt_total:.1f}s ({dt_total / 60:.2f} min).")
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
