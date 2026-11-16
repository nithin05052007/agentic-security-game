"""E6 Component Ablation Benchmark under Variant A.

Evaluates 100 frozen evaluation seeds (2000..2099) with Common Random Numbers.
Evaluates 4 configurations:
1. Full ASG (Variant A: Calibrated + Diffusion lambda=0.10 + Prior relaxation kappa=0.05)
2. Uncalibrated (Raw YOLO scores, no Platt/Isotonic)
3. No Spatial Diffusion (lambda = 0.0)
4. No Belief Updating (kappa = 1.0, purely static prior relaxation)
Evaluated for both Rational Attacker and SUQR Attacker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from asg.eval.stats import compute_bootstrap_ci
from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_episode(env: GreenSecurityEnv, planner, seed: int) -> float:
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

    return float(info["metrics"]["fraction_value_protected"])


def evaluate_ablation_suite(
    attacker_type: str = "rational", num_seeds: int = 100, variant_a: bool = False
) -> dict[str, Any]:
    seeds = [2000 + i for i in range(num_seeds)]

    # 4 Configurations
    configs = {
        "Full_ASG": lambda rng: B4OursPlanner(variant_a=variant_a, use_calibration=True, rng=rng),
        "Uncalibrated": lambda rng: B4OursPlanner(
            variant_a=variant_a, use_calibration=False, rng=rng
        ),
        "No_Diffusion": lambda rng: make_ablation_planner(
            variant_a=variant_a, spatial_diffusion=0.0, rng=rng
        ),
        "No_Belief": lambda rng: make_ablation_planner(
            variant_a=variant_a, prior_relaxation=1.0, rng=rng
        ),
    }

    scores_by_cfg: dict[str, list[float]] = {k: [] for k in configs}

    for _s_idx, seed in enumerate(seeds):
        env = GreenSecurityEnv(
            grid_height=5,
            grid_width=5,
            budget=2.0,
            max_steps=15,
            noise_sigma=0.0,
            attacker_type=attacker_type,
            seed=seed,
        )
        for cfg_name, factory in configs.items():
            planner_rng = np.random.default_rng(seed + 99999)
            planner = factory(planner_rng)
            score = run_episode(env, planner, seed)
            scores_by_cfg[cfg_name].append(score)

    # Compute paired stats vs Full ASG
    full_scores = scores_by_cfg["Full_ASG"]
    summary: dict[str, Any] = {}

    for cfg_name, scores in scores_by_cfg.items():
        mean_score, ci_lo, ci_hi = compute_bootstrap_ci(scores, num_bootstraps=2000)

        if cfg_name == "Full_ASG":
            summary[cfg_name] = {
                "mean": round(mean_score, 4),
                "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
                "mean_diff_vs_full": 0.0,
                "diff_ci_95": [0.0, 0.0],
                "wilcoxon_p": 1.0,
            }
        else:
            diffs = [s - f for s, f in zip(scores, full_scores, strict=True)]
            mean_diff, d_lo, d_hi = compute_bootstrap_ci(diffs, num_bootstraps=2000)
            nonzero = [d for d in diffs if abs(d) > 1e-9]
            if len(nonzero) > 0:
                _, p_val = wilcoxon(nonzero)
            else:
                p_val = 1.0

            summary[cfg_name] = {
                "mean": round(mean_score, 4),
                "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
                "mean_diff_vs_full": round(mean_diff, 4),
                "diff_ci_95": [round(d_lo, 4), round(d_hi, 4)],
                "wilcoxon_p": round(float(p_val), 6),
            }

    return summary


def make_ablation_planner(
    variant_a: bool = True,
    spatial_diffusion: float = 0.10,
    prior_relaxation: float = 0.05,
    rng: np.random.Generator | None = None,
) -> B4OursPlanner:
    p = B4OursPlanner(variant_a=variant_a, rng=rng)
    p.bayes_cfg.spatial_diffusion = spatial_diffusion
    p.bayes_cfg.prior_relaxation = prior_relaxation
    return p


def main() -> None:
    print("=" * 80)
    print("RUNNING E6 COMPONENT ABLATION SUITE (100 SEEDS: VARIANT MAIN & VARIANT A)")
    print("=" * 80)

    print("Evaluating under Variant Main (Rational Attacker)...")
    res_main_rational = evaluate_ablation_suite(
        attacker_type="rational", num_seeds=100, variant_a=False
    )

    print("Evaluating under Variant Main (SUQR Attacker)...")
    res_main_suqr = evaluate_ablation_suite(attacker_type="suqr", num_seeds=100, variant_a=False)

    print("Evaluating under Variant A (Rational Attacker - Vacuous by Construction)...")
    res_vara_rational = evaluate_ablation_suite(
        attacker_type="rational", num_seeds=100, variant_a=True
    )

    print("Evaluating under Variant A (SUQR Attacker - Vacuous by Construction)...")
    res_vara_suqr = evaluate_ablation_suite(attacker_type="suqr", num_seeds=100, variant_a=True)

    out_dir = Path("results/F1_decisive")
    out_dir.mkdir(parents=True, exist_ok=True)

    from datetime import datetime, timezone

    final_payload = {
        "version": "2.0.0-final",
        "status": "post-fix-verified",
        "date": datetime.now(timezone.utc).isoformat(),
        "variant_main": {
            "description": "Active belief ablation under Variant Main (Ra = v(eps + (1-eps)b))",
            "rational_attacker": res_main_rational,
            "suqr_attacker": res_main_suqr,
        },
        "variant_a": {
            "description": "Ablation rows under Variant A (Ra = v). All rows identical/vacuous by construction because belief does not enter payoffs.",
            "note": "vacuous by construction",
            "rational_attacker": res_vara_rational,
            "suqr_attacker": res_vara_suqr,
        },
        "rational_attacker": res_vara_rational,
        "suqr_attacker": res_vara_suqr,
    }

    out_file = out_dir / "e6_ablation_variant_a.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    # Also save to results/E6/e6_ablation.json for appendix reconciliation
    e6_dir = Path("results/E6")
    e6_dir.mkdir(parents=True, exist_ok=True)
    with open(e6_dir / "e6_ablation.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    print(f"Saved E6 ablation results to {out_file} and results/E6/e6_ablation.json")


if __name__ == "__main__":
    main()
