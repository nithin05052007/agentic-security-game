"""Unit tests for information-matched baselines and hybrid planner.

Tests B4NoDetectPlanner, B8ValueGreedyPlanner, and B9CommitVsReactHybridPlanner.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines import (
    B4NoDetectPlanner,
    B8ValueGreedyPlanner,
    B9CommitVsReactHybridPlanner,
)
from asg.sim.env import GreenSecurityEnv


def test_fair_baselines_instantiation_and_step() -> None:
    """Verify that all new fair baselines plan valid coverage within budget."""
    env = GreenSecurityEnv(grid_height=5, grid_width=5, budget=2.0, max_steps=5, seed=42)
    env.reset(seed=42)
    sim_obs = env.get_sim_observation()

    planners = [
        B4NoDetectPlanner(rng=np.random.default_rng(42)),
        B8ValueGreedyPlanner(rng=np.random.default_rng(42)),
        B9CommitVsReactHybridPlanner(rng=np.random.default_rng(42)),
    ]

    for planner in planners:
        planner.reset()
        coverage, action = planner.plan(sim_obs)

        # Budget constraint
        assert float(np.sum(coverage)) <= 2.0001
        assert np.all(coverage >= -1e-7)
        assert np.all(coverage <= 1.0 + 1e-7)

        # Action within bounds and matches budget
        assert len(action) == 25
        assert np.sum(action) <= 2.0 + 1e-7


def test_b4_nodetect_strips_sightings() -> None:
    """Verify that B4NoDetectPlanner always strips camera sightings to zero."""
    planner1 = B4NoDetectPlanner(rng=np.random.default_rng(123))
    planner2 = B4NoDetectPlanner(rng=np.random.default_rng(123))
    env = GreenSecurityEnv(grid_height=5, grid_width=5, seed=123)
    env.reset(seed=123)
    sim_obs1 = env.get_sim_observation()
    sim_obs2 = env.get_sim_observation()

    # Inject artificial detections into observation 1
    sim_obs1.human_detections = [(5, 0.95), (10, 0.88)]
    sim_obs1.animal_detections = [(2, 0.70)]
    # Observation 2 has no detections
    sim_obs2.human_detections = []
    sim_obs2.animal_detections = []

    cov1, act1 = planner1.plan(sim_obs1)
    cov2, act2 = planner2.plan(sim_obs2)

    # Both must produce identical results because B4-NoDetect strips sightings
    assert np.allclose(cov1, cov2)
    assert np.array_equal(act1, act2)
    assert float(np.sum(cov1)) <= 2.0001


def test_b8_value_greedy_targets_highest_prior() -> None:
    """Verify that B8ValueGreedyPlanner prioritizes cells with maximum prior values."""
    planner = B8ValueGreedyPlanner()
    env = GreenSecurityEnv(grid_height=4, grid_width=4, budget=2.0, seed=10)
    env.reset(seed=10)
    sim_obs = env.get_sim_observation()

    coverage, action = planner.plan(sim_obs)
    # Top 2 cells in prior should receive full allocation 1.0
    top2_idx = np.argsort(-sim_obs.prior)[:2]
    for idx in top2_idx:
        assert coverage[idx] == 1.0


def test_b9_hybrid_controller_entropy_coupling() -> None:
    """Verify that B9CommitVsReactHybridPlanner modulates alpha based on detections."""
    hybrid = B9CommitVsReactHybridPlanner()
    env = GreenSecurityEnv(grid_height=5, grid_width=5, budget=2.0, seed=99)
    env.reset(seed=99)
    sim_obs = env.get_sim_observation()

    # Step 1: No detections -> alpha = 0 (commit fully to Stackelberg)
    sim_obs.human_detections = []
    cov1, _ = hybrid.plan(sim_obs)
    assert hybrid.last_alpha == 0.0

    # Step 2: Confirmed detection -> alpha matches confidence up to max_alpha
    sim_obs.human_detections = [(12, 0.75)]
    cov2, _ = hybrid.plan(sim_obs)
    assert np.isclose(hybrid.last_alpha, 0.75)
    assert 0.0 <= hybrid.last_alpha <= hybrid.max_alpha
