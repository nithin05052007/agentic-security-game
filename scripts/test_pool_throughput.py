import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from asg.sim.baselines import ANoDetectPlanner, APerfectPlanner, B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def eval_single(seed_grid_budget):
    seed, g, bf, sigma, arr_mult, variant_a, p_type = seed_grid_budget
    n = g * g
    m = max(1.0, round(bf * n, 2))
    env = GreenSecurityEnv(
        grid_height=g,
        grid_width=g,
        budget=m,
        arrival_rate=0.20 * arr_mult,
        max_steps=15,
        noise_sigma=sigma,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 999)
    if p_type == "ASG":
        p = B4OursPlanner(variant_a=variant_a, rng=rng)
    elif p_type == "NoDetect":
        p = ANoDetectPlanner(rng=rng)
        p.underlying_asg.variant_a = variant_a
    else:
        p = APerfectPlanner(rng=rng)
        p.underlying_asg.variant_a = variant_a

    obs, _ = env.reset(seed=seed)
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
        obs, _, d, _, info = env.step_with_patrol(coverage, act)
        if d:
            break
    return info["metrics"]["fraction_value_protected"]


def test_throughput():
    tasks_5 = [(2000 + i, 5, 0.20, 0.0, 1.0, True, "ASG") for i in range(100)]
    tasks_10 = [(2000 + i, 10, 0.20, 0.0, 1.0, True, "ASG") for i in range(100)]
    tasks_15 = [(2000 + i, 15, 0.20, 0.0, 1.0, True, "ASG") for i in range(20)]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=16) as pool:
        res_5 = list(pool.map(eval_single, tasks_5))
    dt_5 = time.perf_counter() - t0
    print(f"100 seeds on Grid 5x5 with 16 workers: {dt_5:.2f} s ({dt_5 / 100 * 1000:.1f} ms/ep)")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=16) as pool:
        res_10 = list(pool.map(eval_single, tasks_10))
    dt_10 = time.perf_counter() - t0
    print(
        f"100 seeds on Grid 10x10 with 16 workers: {dt_10:.2f} s ({dt_10 / 100 * 1000:.1f} ms/ep)"
    )

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=16) as pool:
        res_15 = list(pool.map(eval_single, tasks_15))
    dt_15 = time.perf_counter() - t0
    print(f"20 seeds on Grid 15x15 with 16 workers: {dt_15:.2f} s ({dt_15 / 20 * 1000:.1f} ms/ep)")


if __name__ == "__main__":
    test_throughput()
