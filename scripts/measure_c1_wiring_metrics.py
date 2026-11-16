"""Measure C1 Belief Wiring metrics across 100 frozen evaluation seeds."""

import numpy as np

from asg.sim.baselines import ANoDetectPlanner, B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_c1_measurements():
    seeds = [2000 + i for i in range(100)]

    # Trackers for Variant A
    l1_diffs_var_a = []
    tp_detections_list = []
    total_poachers = 0
    poachers_detected_before_attack = 0

    # Trackers for Variant Main
    l1_diffs_var_main = []

    print("Running C1 measurements across 100 seeds...")
    for seed in seeds:
        env = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.0, seed=seed
        )

        # Test Variant A
        p_asg_a = B4OursPlanner(variant_a=True, rng=np.random.default_rng(seed + 100))
        p_nodet_a = ANoDetectPlanner(rng=np.random.default_rng(seed + 100))

        obs_dict, _ = env.reset(seed=seed)
        p_asg_a.reset()
        p_nodet_a.reset()

        tp_ep = 0

        for step in range(env.max_steps):
            poachers = [p.row * env.grid.width + p.col for p in env.attackers.active_poachers]

            s_obs = SimObservation(
                step=step,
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
            blind_obs = SimObservation(
                step=step,
                uav_positions=obs_dict["uav_positions"],
                observed_mask=env.latest_observed_mask,
                human_detections=[],
                animal_detections=[],
                animal_values=env.latest_animal_values,
                grid=env.grid,
                budget=env.budget,
                true_poacher_cells=[],
                animal_prior=env.static_animal_prior,
            )

            cov_asg_a, act_asg_a = p_asg_a.plan(s_obs)
            cov_nodet_a, act_nodet_a = p_nodet_a.plan(blind_obs)

            l1_diffs_var_a.append(float(np.sum(np.abs(cov_asg_a - cov_nodet_a))))

            # Count true positive detections
            for cid, _ in env.latest_human_detections:
                if cid in poachers:
                    tp_ep += 1

            obs_dict, _, done, _, info = env.step_with_patrol(cov_asg_a, act_asg_a)
            if done:
                break

        tp_detections_list.append(tp_ep)
        for p in env.attackers.active_poachers:
            total_poachers += 1
            if p.first_detected_step is not None:
                poachers_detected_before_attack += 1

        # Test Variant Main L1 difference
        env_main = GreenSecurityEnv(
            grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.0, seed=seed
        )
        p_asg_m = B4OursPlanner(variant_a=False, rng=np.random.default_rng(seed + 100))
        p_nodet_m = B4OursPlanner(variant_a=False, rng=np.random.default_rng(seed + 100))
        obs_dict_m, _ = env_main.reset(seed=seed)
        p_asg_m.reset()
        p_nodet_m.reset()

        for step in range(env_main.max_steps):
            poachers = [
                p.row * env_main.grid.width + p.col for p in env_main.attackers.active_poachers
            ]
            s_obs_m = SimObservation(
                step=step,
                uav_positions=obs_dict_m["uav_positions"],
                observed_mask=env_main.latest_observed_mask,
                human_detections=env_main.latest_human_detections,
                animal_detections=env_main.latest_animal_detections,
                animal_values=env_main.latest_animal_values,
                grid=env_main.grid,
                budget=env_main.budget,
                true_poacher_cells=poachers,
                animal_prior=env_main.static_animal_prior,
            )
            blind_obs_m = SimObservation(
                step=step,
                uav_positions=obs_dict_m["uav_positions"],
                observed_mask=env_main.latest_observed_mask,
                human_detections=[],
                animal_detections=[],
                animal_values=env_main.latest_animal_values,
                grid=env_main.grid,
                budget=env_main.budget,
                true_poacher_cells=[],
                animal_prior=env_main.static_animal_prior,
            )
            cov_asg_m, act_asg_m = p_asg_m.plan(s_obs_m)
            cov_nodet_m, act_nodet_m = p_nodet_m.plan(blind_obs_m)
            l1_diffs_var_main.append(float(np.sum(np.abs(cov_asg_m - cov_nodet_m))))
            obs_dict_m, _, done, _, _ = env_main.step_with_patrol(cov_asg_m, act_asg_m)
            if done:
                break

    mean_l1_a = np.mean(l1_diffs_var_a)
    mean_l1_m = np.mean(l1_diffs_var_main)
    mean_tp = np.mean(tp_detections_list)
    det_rate = (poachers_detected_before_attack / total_poachers) if total_poachers > 0 else 0.0

    print("\n--- RESULTS ---")
    print(f"Mean L1 coverage diff (Variant A vs NoDetect): {mean_l1_a:.6f}")
    print(f"Mean L1 coverage diff (Variant Main vs NoDetect): {mean_l1_m:.6f}")
    print(f"Mean True-Positive detections per episode: {mean_tp:.4f}")
    print(f"Total poachers: {total_poachers}")
    print(
        f"Poachers detected before attacking: {poachers_detected_before_attack} ({det_rate * 100:.2f}%)"
    )

    return {
        "mean_l1_a": float(mean_l1_a),
        "mean_l1_m": float(mean_l1_m),
        "mean_tp": float(mean_tp),
        "det_rate": float(det_rate),
    }


if __name__ == "__main__":
    run_c1_measurements()
