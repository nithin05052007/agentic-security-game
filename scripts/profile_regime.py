import cProfile
import pstats

import numpy as np

from asg.sim.baselines import B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run():
    env = GreenSecurityEnv(grid_height=15, grid_width=15, budget=10.0, max_steps=15, seed=2000)
    p = B4OursPlanner(variant_a=True, rng=np.random.default_rng(2000))
    obs, _ = env.reset(seed=2000)
    p.reset()
    for s in range(15):
        poachers = [
            p_obj.row * env.grid.width + p_obj.col for p_obj in env.attackers.active_poachers
        ]
        sim_obs = SimObservation(
            step=s,
            uav_positions=obs["uav_positions"],
            observed_mask=env.latest_observed_mask,
            human_detections=env.latest_human_detections,
            animal_detections=env.latest_animal_detections,
            animal_values=env.latest_animal_values,
            grid=env.grid,
            budget=env.budget,
            true_poacher_cells=poachers,
            animal_prior=env.static_animal_prior,
        )
        coverage, act = p.plan(sim_obs)
        obs, _, d, _, _ = env.step_with_patrol(coverage, act)
        if d:
            break


if __name__ == "__main__":
    pr = cProfile.Profile()
    pr.enable()
    run()
    pr.disable()
    ps = pstats.Stats(pr).sort_stats("cumtime")
    ps.print_stats(15)
