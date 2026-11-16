"""Unit tests for Robust Interval Security Game Solver (SPEC §7.4)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from asg.game.origami import solve_origami
from asg.game.payoffs import build_security_game_payoffs
from asg.game.robust_game import (
    build_interval_payoffs,
    solve_robust_sse_lp,
)
from asg.sim.baselines.b7_robust_interval import B7RobustIntervalPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def test_build_interval_payoffs_properties() -> None:
    v_lo = np.array([0.2, 0.4, 0.6])
    v_hi = np.array([0.3, 0.5, 0.8])
    payoffs = build_interval_payoffs(v_lo, v_hi, alpha_d=0.5, alpha_a=0.5)

    assert payoffs.num_targets == 3
    # Check bounds order
    assert np.all(payoffs.r_def_lo <= payoffs.r_def_hi)
    assert np.all(payoffs.c_def_lo <= payoffs.c_def_hi)
    assert np.all(payoffs.r_att_lo <= payoffs.r_att_hi)
    assert np.all(payoffs.c_att_lo <= payoffs.c_att_hi)

    # Check monotonicity condition: R > C
    assert np.all(payoffs.r_def_lo > payoffs.c_def_hi)
    assert np.all(payoffs.r_att_lo > payoffs.c_att_hi)


def test_robust_lp_degenerate_equivalence() -> None:
    """When interval collapses to a point (v_lo == v_hi), robust SSE matches standard SSE."""
    rng = np.random.default_rng(42)
    v_point = rng.uniform(0.2, 0.9, size=6)
    m = 2.0

    # Build degenerate interval
    payoffs_interval = build_interval_payoffs(v_point, v_point, alpha_d=0.5, alpha_a=0.5)
    res_robust = solve_robust_sse_lp(payoffs_interval, m=m)

    # Build standard point payoffs with exact identical arrays
    from asg.game.payoffs import SecurityGamePayoffs
    from asg.game.sse_lp import solve_sse_lp

    payoffs_point = SecurityGamePayoffs(
        Rd=payoffs_interval.r_def_lo,
        Pd=payoffs_interval.c_def_lo,
        Ra=payoffs_interval.r_att_lo,
        Pa=payoffs_interval.c_att_lo,
        num_targets=6,
    )
    res_sse = solve_sse_lp(payoffs_point, m=m)

    # Verify coverage sum equals budget
    assert np.sum(res_robust.coverage) == pytest.approx(m, abs=1e-4)

    # Coverage vectors must match exactly (< 1e-5)
    np.testing.assert_allclose(res_robust.coverage, res_sse.coverage, atol=1e-5)

    # Expected utility must match within tolerance
    assert res_robust.worst_case_utility == pytest.approx(res_sse.defender_value, abs=1e-5)


def test_robust_worst_case_guarantee() -> None:
    """Robust coverage achieves equal or superior worst-case utility over nominal point estimates."""
    rng = np.random.default_rng(123)
    v_mid = rng.uniform(0.3, 0.8, size=8)
    delta = 0.15
    v_lo = np.clip(v_mid - delta, 0.05, 1.0)
    v_hi = np.clip(v_mid + delta, 0.05, 1.0)
    m = 2.0

    payoffs_interval = build_interval_payoffs(v_lo, v_hi, alpha_d=0.5, alpha_a=0.5)
    res_robust = solve_robust_sse_lp(payoffs_interval, m=m)

    # Nominal strategy solving point game at midpoint
    payoffs_point = build_security_game_payoffs(
        v_mid, threat_beliefs=np.zeros(8), c_pen=1.0, g_gain=0.5
    )
    res_nominal = solve_origami(payoffs_point, m=m)

    # Compute worst-case utility of nominal coverage under interval bounds
    # Attacker best responds under worst-case incentive
    c_nom = res_nominal.coverage
    k_nom = int(
        np.argmax(c_nom * payoffs_interval.c_att_hi + (1.0 - c_nom) * payoffs_interval.r_att_hi)
    )
    u_nom_worst = float(
        c_nom[k_nom] * payoffs_interval.r_def_lo[k_nom]
        + (1.0 - c_nom[k_nom]) * payoffs_interval.c_def_lo[k_nom]
    )

    # Robust strategy should guarantee at least as good worst-case utility
    assert res_robust.worst_case_utility >= u_nom_worst - 1e-4, (
        f"Robust U={res_robust.worst_case_utility:.4f} was worse than nominal U={u_nom_worst:.4f}"
    )


def test_robust_coverage_budget_feasibility() -> None:
    for n in (4, 9, 16):
        rng = np.random.default_rng(n)
        v_lo = rng.uniform(0.1, 0.5, size=n)
        v_hi = rng.uniform(0.5, 0.9, size=n)
        m = 1.5

        payoffs = build_interval_payoffs(v_lo, v_hi)
        res = solve_robust_sse_lp(payoffs, m=m)

        assert res.status == "optimal"
        assert np.sum(res.coverage) <= m + 1e-5
        assert np.all(res.coverage >= -1e-6)
        assert np.all(res.coverage <= 1.0 + 1e-6)


def test_b7_robust_interval_planner_closed_loop_sim() -> None:
    env = GreenSecurityEnv(
        grid_height=5,
        grid_width=5,
        num_uavs=1,
        budget=1.0,
        noise_sigma=0.2,
        seed=202,
    )
    obs_dict, _ = env.reset()

    planner = B7RobustIntervalPlanner(
        uncertainty_half_width=0.20,
        rng=np.random.default_rng(202),
    )
    planner.reset()

    rewards: list[float] = []
    for step_num in range(20):
        sim_obs = SimObservation(
            step=step_num,
            uav_positions=obs_dict["uav_positions"],
            observed_mask=env.latest_observed_mask,
            human_detections=env.latest_human_detections,
            animal_detections=env.latest_animal_detections,
            animal_values=env.latest_animal_values,
            grid=env.grid,
            budget=1.0,
            true_poacher_cells=[],
        )
        coverage, action = planner.plan(sim_obs)

        assert np.sum(coverage) <= 1.0 + 1e-4
        assert np.all(action >= 0.0)

        obs_dict, reward, done, _, info = env.step_with_patrol(coverage, action)
        rewards.append(reward)
        if done:
            break

    assert len(rewards) == 20
    summary = info["metrics"]
    assert "fraction_value_protected" in summary


@settings(max_examples=25, deadline=5000)
@given(
    n=st.integers(min_value=3, max_value=8),
    m_fraction=st.floats(min_value=0.2, max_value=0.8),
)
def test_hypothesis_robust_game_properties(n: int, m_fraction: float) -> None:
    rng = np.random.default_rng(n * 10)
    v_a = rng.uniform(0.1, 0.9, size=n)
    v_b = rng.uniform(0.1, 0.9, size=n)
    v_lo = np.minimum(v_a, v_b)
    v_hi = np.maximum(v_a, v_b)
    budget = max(1.0, float(n) * m_fraction)

    payoffs = build_interval_payoffs(v_lo, v_hi)
    res = solve_robust_sse_lp(payoffs, m=budget)

    assert res.status == "optimal"
    assert np.sum(res.coverage) <= budget + 1e-4
    assert np.all(res.coverage >= -1e-6)
    assert np.all(res.coverage <= 1.0 + 1e-6)
    assert np.isfinite(res.worst_case_utility)
    assert res.target_utilities[res.attacked_target] == pytest.approx(
        res.worst_case_utility, abs=1e-5
    )
