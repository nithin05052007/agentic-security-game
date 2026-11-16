import numpy as np

from asg.game.payoffs import build_security_game_payoffs
from asg.sim.baselines.a_nodetect import ANoDetectPlanner
from asg.sim.baselines.b1_static_sse import B1StaticPriorSSEPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def inspect_c3_differences():
    seed = 2000
    env = GreenSecurityEnv(
        grid_height=5, grid_width=5, budget=2.0, max_steps=15, noise_sigma=0.0, seed=seed
    )
    obs_dict, _ = env.reset(seed=seed)

    # 1. B1 Planner Payoffs (as currently implemented)
    p_b1 = B1StaticPriorSSEPlanner(rng=np.random.default_rng(seed))

    n = env.grid.num_cells
    b_prior = np.full(n, p_b1.b0_val, dtype=np.float64)
    v_prior = env.static_animal_prior.copy()

    payoffs_b1 = build_security_game_payoffs(
        animal_values=v_prior,
        threat_beliefs=b_prior,
    )

    # 2. A-NoDetect Payoffs
    p_nodet = ANoDetectPlanner(rng=np.random.default_rng(seed))
    blind_obs = SimObservation(
        step=0,
        uav_positions=obs_dict["uav_positions"],
        observed_mask=env.latest_observed_mask,
        human_detections=[],
        animal_detections=env.latest_animal_detections,
        animal_values=env.latest_animal_values,
        grid=env.grid,
        budget=env.budget,
        true_poacher_cells=[],
        animal_prior=env.static_animal_prior,
    )

    # In ANoDetect, step 0 filter step gives:
    b_threat, v_animal = (
        p_nodet.underlying_asg.filter.step(
            observed_mask=blind_obs.observed_mask,
            human_detections=[],
            animal_detections=blind_obs.animal_detections,
        )
        if p_nodet.underlying_asg.filter is not None
        else (np.full(n, 0.05), v_prior)
    )

    eff_v = np.maximum(v_animal, blind_obs.prior)
    payoffs_nodet = build_security_game_payoffs(
        animal_values=eff_v,
        threat_beliefs=b_threat,
        c_pen=1.0,
        g_gain=1.0,
        variant_a=True,
    )

    print("=== B1 Payoffs (first 5 cells) ===")
    print("Ra:", payoffs_b1.Ra[:5])
    print("Pa:", payoffs_b1.Pa[:5])
    print("Rd:", payoffs_b1.Rd[:5])
    print("Pd:", payoffs_b1.Pd[:5])
    print("c_pen:", payoffs_b1.Pa[0])

    print("\n=== A-NoDetect Payoffs (first 5 cells) ===")
    print("Ra:", payoffs_nodet.Ra[:5])
    print("Pa:", payoffs_nodet.Pa[:5])
    print("Rd:", payoffs_nodet.Rd[:5])
    print("Pd:", payoffs_nodet.Pd[:5])
    print("c_pen:", payoffs_nodet.Pa[0])

    # Now build B1 under Variant A:
    payoffs_b1_var_a = build_security_game_payoffs(
        animal_values=v_prior,
        threat_beliefs=b_prior,
        c_pen=1.0,
        g_gain=1.0,
        variant_a=True,
    )
    print("\n=== B1 under Variant A Payoffs (first 5 cells) ===")
    print("Ra:", payoffs_b1_var_a.Ra[:5])
    print("Pa:", payoffs_b1_var_a.Pa[:5])
    print("Rd:", payoffs_b1_var_a.Rd[:5])
    print("Pd:", payoffs_b1_var_a.Pd[:5])

    from asg.game.origami import solve_origami

    cov_b1_main = solve_origami(payoffs_b1, m=2.0).coverage
    cov_b1_vara = solve_origami(payoffs_b1_var_a, m=2.0).coverage
    cov_nodet, _ = p_nodet.plan(blind_obs)

    print("\n=== Equilibrium Coverage Comparison ===")
    print("B1 (Variant Main) coverage:", cov_b1_main[:5])
    print("B1 (Variant A) coverage:   ", cov_b1_vara[:5])
    print("A-NoDetect coverage:       ", cov_nodet[:5])
    print("Max diff |B1_VarA - A-NoDetect|:", np.max(np.abs(cov_b1_vara - cov_nodet)))


if __name__ == "__main__":
    inspect_c3_differences()
