import numpy as np

from asg.sim.baselines import ANoDetectPlanner, B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def test_diff():
    seed = 2000
    for sigma in [0.0, 0.2]:
        env1 = GreenSecurityEnv(
            grid_height=5,
            grid_width=5,
            budget=2.0,
            max_steps=15,
            noise_sigma=sigma,
            attacker_type="rational",
            seed=seed,
        )
        env2 = GreenSecurityEnv(
            grid_height=5,
            grid_width=5,
            budget=2.0,
            max_steps=15,
            noise_sigma=sigma,
            attacker_type="rational",
            seed=seed,
        )

        p1 = B4OursPlanner(variant_a=True, rng=np.random.default_rng(seed + 99999))
        p2 = ANoDetectPlanner(rng=np.random.default_rng(seed + 99999))

        obs1, _ = env1.reset(seed=seed)
        obs2, _ = env2.reset(seed=seed)
        p1.reset()
        p2.reset()

        print(f"\n--- SIGMA {sigma} ---")
        for step in range(env1.max_steps):
            poachers1 = [p.row * env1.grid.width + p.col for p in env1.attackers.active_poachers]
            poachers2 = [p.row * env2.grid.width + p.col for p in env2.attackers.active_poachers]

            s_obs1 = SimObservation(
                step=step,
                uav_positions=obs1["uav_positions"],
                observed_mask=env1.latest_observed_mask,
                human_detections=env1.latest_human_detections,
                animal_detections=env1.latest_animal_detections,
                animal_values=env1.latest_animal_values,
                grid=env1.grid,
                budget=env1.budget,
                true_poacher_cells=poachers1,
                animal_prior=env1.static_animal_prior,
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
            cov1, act1 = p1.plan(s_obs1)
            cov2, act2 = p2.plan(s_obs2)

            diff_cov = np.max(np.abs(cov1 - cov2))
            diff_act = np.max(np.abs(act1 - act2))

            if diff_cov > 1e-6 or diff_act > 0:
                print(
                    f"Step {step}: diff_cov={diff_cov:.6f}, diff_act={diff_act}, h_dets={env1.latest_human_detections}, a_dets={len(env1.latest_animal_detections)}"
                )

            obs1, _, done1, _, info1 = env1.step_with_patrol(cov1, act1)
            obs2, _, done2, _, info2 = env2.step_with_patrol(cov2, act2)
            if done1 or done2:
                break
        print(
            f"Final metric: B4={info1['metrics']['fraction_value_protected']}, NoDetect={info2['metrics']['fraction_value_protected']}"
        )


if __name__ == "__main__":
    test_diff()
