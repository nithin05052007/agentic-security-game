"""Diagnostic script: Diff ASG (B4) vs B4-NoDetect when detections are zero.

Reference: Step 2 of Phase 6b Plan.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.b4_nodetect import B4NoDetectPlanner
from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def diff_step_by_step(seed: int = 42, sigma: float = 0.20) -> None:
    env_asg = GreenSecurityEnv(
        grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=sigma, seed=seed
    )
    env_nodet = GreenSecurityEnv(
        grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=sigma, seed=seed
    )

    obs_asg, _ = env_asg.reset(seed=seed)
    obs_nodet, _ = env_nodet.reset(seed=seed)

    planner_asg = B4OursPlanner(rng=np.random.default_rng(seed))
    planner_nodet = B4NoDetectPlanner(rng=np.random.default_rng(seed))

    planner_asg.reset()
    planner_nodet.reset()

    print(f"DIAGNOSING ASG vs NoDetect on seed={seed}, sigma={sigma}")
    print("-" * 60)

    for step in range(env_asg.max_steps):
        poachers_asg = [
            p.row * env_asg.grid.width + p.col for p in env_asg.attackers.active_poachers
        ]
        poachers_nodet = [
            p.row * env_nodet.grid.width + p.col for p in env_nodet.attackers.active_poachers
        ]

        assert poachers_asg == poachers_nodet, f"Step {step}: Poachers desynchronized!"

        sim_obs_asg = env_asg.get_sim_observation()
        sim_obs_nodet = env_nodet.get_sim_observation()

        # Detections received
        n_human_dets_asg = len(sim_obs_asg.human_detections)
        n_animal_dets_asg = len(sim_obs_asg.animal_detections)

        # Force both detections to zero in sim_obs_asg to test zero-detection bit identity
        sim_obs_asg_empty = SimObservation(
            step=sim_obs_asg.step,
            uav_positions=sim_obs_asg.uav_positions,
            observed_mask=sim_obs_asg.observed_mask,
            human_detections=[],
            animal_detections=[],
            animal_values=sim_obs_asg.animal_values,
            grid=sim_obs_asg.grid,
            budget=sim_obs_asg.budget,
            true_poacher_cells=sim_obs_asg.true_poacher_cells,
            animal_prior=sim_obs_asg.animal_prior,
        )

        cov_asg, act_asg = planner_asg.plan(sim_obs_asg_empty)
        cov_nodet, act_nodet = planner_nodet.plan(sim_obs_nodet)

        cov_diff = float(np.max(np.abs(cov_asg - cov_nodet)))
        act_diff = int(np.sum(act_asg != act_nodet))

        b_asg = planner_asg.filter.belief if planner_asg.filter is not None else None
        b_nodet = (
            planner_nodet.underlying_asg.filter.belief
            if planner_nodet.underlying_asg.filter is not None
            else None
        )
        b_diff = (
            float(np.max(np.abs(b_asg - b_nodet)))
            if b_asg is not None and b_nodet is not None
            else 0.0
        )

        v_asg = planner_asg.filter.animal_value if planner_asg.filter is not None else None
        v_nodet = (
            planner_nodet.underlying_asg.filter.animal_value
            if planner_nodet.underlying_asg.filter is not None
            else None
        )
        v_diff = (
            float(np.max(np.abs(v_asg - v_nodet)))
            if v_asg is not None and v_nodet is not None
            else 0.0
        )

        print(
            f"Step {step:2d} | human_dets={n_human_dets_asg} animal_dets={n_animal_dets_asg} | "
            f"cov_diff={cov_diff:.6e} act_diff={act_diff} b_diff={b_diff:.6e} v_diff={v_diff:.6e}"
        )

        obs_asg, rew_asg, done_asg, _, info_asg = env_asg.step_with_patrol(cov_asg, act_asg)
        obs_nodet, rew_nodet, done_nodet, _, info_nodet = env_nodet.step_with_patrol(
            cov_nodet, act_nodet
        )

        assert done_asg == done_nodet

    score_asg = info_asg["metrics"]["fraction_value_protected"]
    score_nodet = info_nodet["metrics"]["fraction_value_protected"]
    print("-" * 60)
    print(
        f"FINAL SCORE: ASG={score_asg:.4f} | NoDetect={score_nodet:.4f} | diff={score_asg - score_nodet:.4f}"
    )


if __name__ == "__main__":
    diff_step_by_step(seed=42, sigma=0.20)
