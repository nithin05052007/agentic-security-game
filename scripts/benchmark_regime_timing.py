import time

import numpy as np

from asg.sim.baselines import B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv

for g in [5, 10, 15]:
    env = GreenSecurityEnv(
        grid_height=g, grid_width=g, budget=max(1.0, 0.2 * g * g), max_steps=15, seed=2000
    )
    p = B4OursPlanner(variant_a=True, rng=np.random.default_rng(2000))
    t0 = time.perf_counter()
    obs_dict, _ = env.reset(seed=2000)
    p.reset()
    for s in range(env.max_steps):
        poachers = [
            p_obj.row * env.grid.width + p_obj.col for p_obj in env.attackers.active_poachers
        ]
        sim_obs = SimObservation(
            step=s,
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
        coverage, action = p.plan(sim_obs)
        obs_dict, _, done, _, _ = env.step_with_patrol(coverage, action)
        if done:
            break
    dt = time.perf_counter() - t0
    print(f"Grid {g}x{g} (N={g * g}): 15-step episode took {dt * 1000:.2f} ms")
