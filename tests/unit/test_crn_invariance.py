"""Regression test for Common Random Numbers (CRN) invariance.

Reference: Phase 6b, Claude Review of Revision 2.

Detector-free planners (B0 Uniform, B1 Static SSE, B4-NoDetect) never consume
or depend on camera detections. Therefore, in a properly decoupled simulation
environment with Common Random Numbers, their episode outcomes (fraction of value
protected, attacks prevented, etc.) must be 100% invariant to changes in sensor
noise sigma for the same episode seed.

On the initial codebase (where world, attacker, and sensor share a single RNG),
changing sigma changes sensor random draws, shifting poacher/animal trajectories
and causing this test to FAIL. After CRN refactoring, this test must PASS.
"""

from __future__ import annotations

import numpy as np
import pytest

from asg.sim.baselines import (
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B4NoDetectPlanner,
    B4OursPlanner,
)
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def test_asg_vs_nodetect_bit_identity_when_detections_empty() -> None:
    """When camera sightings are empty, ASG and B4-NoDetect must be 100% bit-identical.

    Directly verifies Step 2 of Phase 6b: no hidden state, no extra random draws,
    and identical mathematical trajectories when detections are stripped.
    """
    seed = 999
    grid_size = 5
    budget = 2.0
    steps = 10

    env = GreenSecurityEnv(grid_height=grid_size, grid_width=grid_size, budget=budget, seed=seed)
    env.reset(seed=seed)

    asg = B4OursPlanner(rng=np.random.default_rng(seed))
    nodet = B4NoDetectPlanner(rng=np.random.default_rng(seed))
    asg.reset()
    nodet.reset()

    for s in range(steps):
        sim_obs = env.get_sim_observation()
        # Force empty sightings
        sim_obs.human_detections = []
        sim_obs.animal_detections = []

        cov_asg, act_asg = asg.plan(sim_obs)
        cov_nodet, act_nodet = nodet.plan(sim_obs)

        assert np.array_equal(cov_asg, cov_nodet), f"Coverage mismatch at step {s}"
        assert np.array_equal(act_asg, act_nodet), f"Action realization mismatch at step {s}"

        assert asg.filter is not None
        assert nodet.underlying_asg.filter is not None
        assert np.array_equal(asg.filter.belief, nodet.underlying_asg.filter.belief)
        assert np.array_equal(asg.filter.animal_value, nodet.underlying_asg.filter.animal_value)


def run_episode_score(planner_cls: type, sigma: float, seed: int) -> float:
    env = GreenSecurityEnv(
        grid_height=5,
        grid_width=5,
        budget=2.0,
        max_steps=15,
        noise_sigma=sigma,
        seed=seed,
    )
    obs_dict, _ = env.reset(seed=seed)
    planner = planner_cls(rng=np.random.default_rng(seed))
    planner.reset()

    for step_num in range(env.max_steps):
        poacher_cids = [p.row * env.grid.width + p.col for p in env.attackers.active_poachers]
        sim_obs = SimObservation(
            step=step_num,
            uav_positions=obs_dict["uav_positions"],
            observed_mask=env.latest_observed_mask,
            human_detections=env.latest_human_detections,
            animal_detections=env.latest_animal_detections,
            animal_values=env.latest_animal_values,
            grid=env.grid,
            budget=env.budget,
            true_poacher_cells=poacher_cids,
            animal_prior=env.static_animal_prior,
        )
        coverage, action = planner.plan(sim_obs)
        obs_dict, _, done, _, info = env.step_with_patrol(coverage, action)
        if done:
            break

    return float(info["metrics"]["fraction_value_protected"])


@pytest.mark.parametrize("seed", [42, 101, 777, 2024, 9999])
@pytest.mark.parametrize(
    "planner_cls", [B0UniformPlanner, B1StaticPriorSSEPlanner, B4NoDetectPlanner]
)
def test_detector_free_planner_invariance_across_sigma(planner_cls: type, seed: int) -> None:
    """Detector-free planners must yield identical outcomes across sigma for identical seed."""
    score_clean = run_episode_score(planner_cls, sigma=0.0, seed=seed)
    score_noisy = run_episode_score(planner_cls, sigma=0.2, seed=seed)

    assert score_clean == score_noisy, (
        f"CRN violation in {planner_cls.__name__} (seed={seed}): score at sigma=0.0 was {score_clean:.4f}, "
        f"but at sigma=0.2 was {score_noisy:.4f}. Changing sensor noise must not alter the world!"
    )
