"""Unit tests verifying C2: Sensor isolation and zero-detection bit identity."""

import numpy as np
import pytest

from asg.sim.baselines import ANoDetectPlanner, APerfectPlanner, B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def test_perfect_sensor_constant_across_sigma():
    """Verify that A-Perfect is invariant to detector noise sigma."""
    seeds = [2000, 2001, 2002]
    for seed in seeds:
        env0 = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.0, seed=seed
        )
        env2 = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.2, seed=seed
        )

        p0 = APerfectPlanner(rng=np.random.default_rng(seed + 99999))
        p2 = APerfectPlanner(rng=np.random.default_rng(seed + 99999))

        obs0, _ = env0.reset(seed=seed)
        obs2, _ = env2.reset(seed=seed)
        p0.reset()
        p2.reset()

        for step in range(env0.max_steps):
            poachers0 = [p.row * env0.grid.width + p.col for p in env0.attackers.active_poachers]
            poachers2 = [p.row * env2.grid.width + p.col for p in env2.attackers.active_poachers]

            s_obs0 = SimObservation(
                step=step,
                uav_positions=obs0["uav_positions"],
                observed_mask=env0.latest_observed_mask,
                human_detections=env0.latest_human_detections,
                animal_detections=env0.latest_animal_detections,
                animal_values=env0.latest_animal_values,
                grid=env0.grid,
                budget=env0.budget,
                true_poacher_cells=poachers0,
                animal_prior=env0.static_animal_prior,
            )
            s_obs2 = SimObservation(
                step=step,
                uav_positions=obs2["uav_positions"],
                observed_mask=env2.latest_observed_mask,
                human_detections=env2.latest_human_detections,
                animal_detections=env2.latest_animal_detections,
                animal_values=env2.latest_animal_values,
                grid=env2.grid,
                budget=env2.budget,
                true_poacher_cells=poachers2,
                animal_prior=env2.static_animal_prior,
            )

            cov0, act0 = p0.plan(s_obs0)
            cov2, act2 = p2.plan(s_obs2)

            assert np.allclose(cov0, cov2, atol=1e-7), f"A-Perfect coverage diverged at step {step}"
            assert np.array_equal(act0, act2), f"A-Perfect action diverged at step {step}"

            obs0, _, done0, _, info0 = env0.step_with_patrol(cov0, act0)
            obs2, _, done2, _, info2 = env2.step_with_patrol(cov2, act2)
            if done0 or done2:
                break

        val0 = info0["metrics"]["fraction_value_protected"]
        val2 = info2["metrics"]["fraction_value_protected"]
        assert val0 == pytest.approx(val2, abs=1e-7)


def test_asg_equals_nodetect_when_zero_detections():
    """Verify that when human detections are zero, ASG-A and A-NoDetect produce identical coverage."""
    seeds = [2000, 2001, 2002]
    # At sigma=0.20, empirical sensitivity and false positive rate are 0.0000
    for seed in seeds:
        env_asg = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.20, seed=seed
        )
        env_nod = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.20, seed=seed
        )

        p_asg = B4OursPlanner(variant_a=True, rng=np.random.default_rng(seed + 88888))
        p_nod = ANoDetectPlanner(rng=np.random.default_rng(seed + 88888))

        obs_asg, _ = env_asg.reset(seed=seed)
        obs_nod, _ = env_nod.reset(seed=seed)
        p_asg.reset()
        p_nod.reset()

        for step in range(env_asg.max_steps):
            assert len(env_asg.latest_human_detections) == 0, (
                "Expected zero human detections at sigma=0.20"
            )

            poachers_asg = [
                p.row * env_asg.grid.width + p.col for p in env_asg.attackers.active_poachers
            ]
            poachers_nod = [
                p.row * env_nod.grid.width + p.col for p in env_nod.attackers.active_poachers
            ]

            s_obs_asg = SimObservation(
                step=step,
                uav_positions=obs_asg["uav_positions"],
                observed_mask=env_asg.latest_observed_mask,
                human_detections=env_asg.latest_human_detections,
                animal_detections=env_asg.latest_animal_detections,
                animal_values=env_asg.latest_animal_values,
                grid=env_asg.grid,
                budget=env_asg.budget,
                true_poacher_cells=poachers_asg,
                animal_prior=env_asg.static_animal_prior,
            )
            s_obs_nod = SimObservation(
                step=step,
                uav_positions=obs_nod["uav_positions"],
                observed_mask=env_nod.latest_observed_mask,
                human_detections=env_nod.latest_human_detections,
                animal_detections=env_nod.latest_animal_detections,
                animal_values=env_nod.latest_animal_values,
                grid=env_nod.grid,
                budget=env_nod.budget,
                true_poacher_cells=poachers_nod,
                animal_prior=env_nod.static_animal_prior,
            )

            cov_asg, act_asg = p_asg.plan(s_obs_asg)
            cov_nod, act_nod = p_nod.plan(s_obs_nod)

            assert np.allclose(cov_asg, cov_nod, atol=1e-7), f"Coverage diverged at step {step}"
            assert np.array_equal(act_asg, act_nod), f"Sampled actions diverged at step {step}"

            obs_asg, _, done_asg, _, info_asg = env_asg.step_with_patrol(cov_asg, act_asg)
            obs_nod, _, done_nod, _, info_nod = env_nod.step_with_patrol(cov_nod, act_nod)
            if done_asg or done_nod:
                break

        val_asg = info_asg["metrics"]["fraction_value_protected"]
        val_nod = info_nod["metrics"]["fraction_value_protected"]
        assert val_asg == pytest.approx(val_nod, abs=1e-7)
