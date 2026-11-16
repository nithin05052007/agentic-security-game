import numpy as np

from asg.sim.env import GreenSecurityEnv


def verify_animal_desync():
    seed = 2000
    env_s0 = GreenSecurityEnv(
        grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.0, seed=seed
    )
    env_s2 = GreenSecurityEnv(
        grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.2, seed=seed
    )

    obs_s0, _ = env_s0.reset(seed=seed)
    obs_s2, _ = env_s2.reset(seed=seed)

    print("At step 0:")
    print("sigma=0.0 animal dets:", env_s0.latest_animal_detections)
    print("sigma=0.2 animal dets:", env_s2.latest_animal_detections)

    # Step both with identical zero action
    act = np.zeros(25)
    obs_s0, _, _, _, _ = env_s0.step(act)
    obs_s2, _, _, _, _ = env_s2.step(act)

    print("At step 1:")
    print("sigma=0.0 human dets:", env_s0.latest_human_detections)
    print("sigma=0.2 human dets:", env_s2.latest_human_detections)
    print("sigma=0.0 animal dets:", env_s0.latest_animal_detections)
    print("sigma=0.2 animal dets:", env_s2.latest_animal_detections)


if __name__ == "__main__":
    verify_animal_desync()
