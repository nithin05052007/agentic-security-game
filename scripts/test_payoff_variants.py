"""Test payoff mapping variants on tuning seeds (1000..1019).

Compares:
1. Standard B4 (Variant Main: Ra = v * (eps + (1-eps)*b))
2. B4 Variant A (Ra = v, belief enters threat weighting)
3. B1 Static-Prior SSE
4. B4-PerfectSensor (with both variants)
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines import (
    B1StaticPriorSSEPlanner,
    B4OursPlanner,
    B4PerfectSensorPlanner,
)
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def evaluate_planner_on_tuning_seeds(planner_fn, num_seeds: int = 20, sigma: float = 0.0) -> float:
    scores = []
    for i in range(num_seeds):
        seed = 1000 + i  # Tuning seeds
        env = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=sigma, seed=seed
        )
        obs_dict, _ = env.reset(seed=seed)
        planner = planner_fn(seed)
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
        scores.append(info["metrics"]["fraction_value_protected"])
    return float(np.mean(scores))


if __name__ == "__main__":
    print("Evaluating Payoff Mapping Variants on Tuning Seeds 1000..1019 (sigma=0.0):")

    b1_score = evaluate_planner_on_tuning_seeds(
        lambda s: B1StaticPriorSSEPlanner(rng=np.random.default_rng(s))
    )
    print(f"B1 Static Prior SSE: {b1_score:.4f}")

    b4_main_score = evaluate_planner_on_tuning_seeds(
        lambda s: B4OursPlanner(rng=np.random.default_rng(s))
    )
    print(f"B4 Ours (Variant Main): {b4_main_score:.4f}")

    # Test B4 with Variant A
    b4_var_a_score = evaluate_planner_on_tuning_seeds(
        lambda s: B4OursPlanner(variant_a=True, rng=np.random.default_rng(s))
    )
    print(f"B4 Ours (Variant A: Ra = v): {b4_var_a_score:.4f}")

    b4_perf_main = evaluate_planner_on_tuning_seeds(
        lambda s: B4PerfectSensorPlanner(rng=np.random.default_rng(s))
    )
    print(f"B4 Perfect Sensor (Variant Main): {b4_perf_main:.4f}")

    # Perfect sensor with Variant A
    def make_perf_var_a(s):
        p = B4PerfectSensorPlanner(rng=np.random.default_rng(s))
        p.underlying_asg.variant_a = True
        return p

    # B2 Reactive
    from asg.sim.baselines import B2BinaryReactivePlanner, B9CommitVsReactHybridPlanner

    b2_score = evaluate_planner_on_tuning_seeds(
        lambda s: B2BinaryReactivePlanner(rng=np.random.default_rng(s))
    )
    print(f"B2 Binary Reactive: {b2_score:.4f}")

    # B9 Hybrid with Variant Main vs Variant A
    b9_main = evaluate_planner_on_tuning_seeds(
        lambda s: B9CommitVsReactHybridPlanner(rng=np.random.default_rng(s))
    )
    print(f"B9 Hybrid (Variant Main): {b9_main:.4f}")

    def make_b9_var_a(s):
        p = B9CommitVsReactHybridPlanner(rng=np.random.default_rng(s))
        p.asg_core.variant_a = True
        return p

    b9_var_a = evaluate_planner_on_tuning_seeds(make_b9_var_a)
    print(f"B9 Hybrid (Variant A): {b9_var_a:.4f}")
