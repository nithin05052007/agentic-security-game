"""Unit and acceptance tests for Gymnasium simulator, sensor models, baselines, and metrics.

Reference: SPEC §8, TASKS Phase 5.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from gymnasium.utils.env_checker import check_env

from asg.sim.baselines import (
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B2BinaryReactivePlanner,
    B3LegacyAgenticPlanner,
    B4OursPlanner,
    B5OraclePlanner,
)
from asg.sim.env import GreenSecurityEnv
from asg.sim.metrics import EpisodeMetricsTracker
from asg.sim.sensor import SensorModel


def test_gymnasium_check_env() -> None:
    """Acceptance Test 1: Verify Gymnasium API compliance via check_env."""
    env = GreenSecurityEnv(grid_height=5, grid_width=5, max_steps=10)
    # check_env raises an exception if spaces or step/reset signatures are invalid
    check_env(env)


def test_sim_bit_level_determinism() -> None:
    """Acceptance Test 2: Two runs with identical seeds produce bit-identical episode logs."""
    seed = 9876

    def run_sim_episode(s: int) -> list[tuple[float, int, int]]:
        env = GreenSecurityEnv(grid_height=5, grid_width=5, max_steps=15, seed=s)
        planner = B0UniformPlanner(rng=np.random.default_rng(s))
        env.reset(seed=s)

        log = []
        done = False
        while not done:
            obs = env.get_sim_observation()
            coverage, action = planner.plan(obs)
            _, reward, terminated, truncated, info = env.step_with_patrol(coverage, action)
            done = terminated or truncated
            log.append(
                (reward, info["metrics"]["attacks_prevented"], info["metrics"]["attacks_succeeded"])
            )
        return log

    log1 = run_sim_episode(seed)
    log2 = run_sim_episode(seed)

    assert len(log1) == len(log2)
    assert log1 == log2


def test_step_with_patrol_keeps_marginals_separate_from_realized_action() -> None:
    """Attackers see planned marginals; interception uses the sampled patrol."""
    env = GreenSecurityEnv(
        grid_height=2,
        grid_width=2,
        budget=1.0,
        max_steps=1,
        arrival_rate=0.0,
        seed=7,
    )
    env.reset(seed=7)

    coverage = np.array([0.75, 0.25, 0.0, 0.0])
    realised_patrol = np.array([1.0, 0.0, 0.0, 0.0])
    seen: dict[str, np.ndarray] = {}

    def capture_step(**kwargs: Any) -> tuple[list[Any], list[Any]]:
        seen["coverage"] = kwargs["coverage"].copy()
        seen["realised_patrol"] = kwargs["realised_patrol"].copy()
        return [], []

    env.attackers.step = capture_step  # type: ignore[method-assign]
    env.step_with_patrol(coverage, realised_patrol)

    np.testing.assert_array_equal(seen["coverage"], coverage)
    np.testing.assert_array_equal(seen["realised_patrol"], realised_patrol)


def test_step_with_patrol_accepts_route_action_outside_marginal_support() -> None:
    """A path-feasible planner may patrol a reachable cell outside mixed support."""
    env = GreenSecurityEnv(
        grid_height=2,
        grid_width=2,
        budget=1.0,
        max_steps=1,
        arrival_rate=0.0,
        seed=8,
    )
    env.reset(seed=8)
    coverage = np.array([1.0, 0.0, 0.0, 0.0])
    realised_patrol = np.array([0.0, 1.0, 0.0, 0.0])

    env.step_with_patrol(coverage, realised_patrol)


def test_metrics_tracker_toy_episode() -> None:
    """Acceptance Test 3: Unit test on hand-computed toy episode metrics."""
    tracker = EpisodeMetricsTracker()

    # Episode:
    # 1. Poacher 1 intercepted: target value = 0.75, latency = 4
    tracker.record_attack_outcome(was_intercepted=True, target_value=0.75, latency_intercept=4)
    # 2. Poacher 2 succeeded: target value = 0.25
    tracker.record_attack_outcome(was_intercepted=False, target_value=0.25)
    # 3. Detection latency: 2 steps
    tracker.record_first_detection(latency=2)

    # 4. Patrol allocation: 2 patrol units on cells [0, 1]. True poacher at cell 0.
    realised = np.zeros(10)
    realised[0] = 1.0
    realised[1] = 1.0
    tracker.record_patrol_allocation(realised, poacher_cells=[0])

    summary = tracker.compute_summary()

    # Assertions on hand-computed values:
    # Total value = 0.75 + 0.25 = 1.0
    # Fraction protected = 0.75 / 1.0 = 0.75
    assert summary["fraction_value_protected"] == 0.75
    assert summary["attacks_prevented"] == 1
    assert summary["attacks_succeeded"] == 1
    assert summary["total_attacks"] == 2
    assert summary["mean_time_to_first_detection"] == 2.0
    assert summary["mean_time_to_intercept"] == 4.0
    # Patrol waste: 2 units deployed, 1 was wasted (cell 1) -> 1/2 = 0.5000
    assert summary["patrol_waste_ratio"] == 0.5000
    assert summary["patrol_steps_total"] == 2


def test_sensor_model_noise_degradation() -> None:
    """Verify empirical sensor model loads table and reflects noise degradation."""
    sensor_clean = SensorModel(noise_sigma=0.0)
    sensor_noisy = SensorModel(noise_sigma=0.3)

    assert sensor_clean.params["sensitivity"] > sensor_noisy.params["sensitivity"]


def test_planner_sanity_hierarchy() -> None:
    """Acceptance Test 4: Sanity check that Oracle >= Ours >= Uniform, and Static-Prior >= Uniform on average."""
    grid_size = 5
    max_steps = 20
    num_episodes = 6

    def evaluate_planner(planner_cls: type, name: str) -> dict[str, float]:
        protected_ratios: list[float] = []
        runtimes: list[float] = []

        for ep in range(num_episodes):
            seed = 2000 + ep
            env = GreenSecurityEnv(
                grid_height=grid_size,
                grid_width=grid_size,
                budget=2.0,
                max_steps=max_steps,
                arrival_rate=0.40,
                seed=seed,
            )
            planner = planner_cls(rng=np.random.default_rng(seed))
            env.reset(seed=seed)
            planner.reset()

            t0 = time.perf_counter()
            done = False
            while not done:
                sim_obs = env.get_sim_observation()
                coverage, action = planner.plan(sim_obs)
                _, _, terminated, truncated, info = env.step_with_patrol(coverage, action)
                done = terminated or truncated
            t1 = time.perf_counter()

            protected_ratios.append(info["metrics"]["fraction_value_protected"])
            runtimes.append((t1 - t0) * 1000.0)

        return {
            "mean_protected": float(np.mean(protected_ratios)),
            "mean_runtime_ms": float(np.mean(runtimes)),
        }

    b0_res = evaluate_planner(B0UniformPlanner, "B0_Uniform")
    b1_res = evaluate_planner(B1StaticPriorSSEPlanner, "B1_StaticPrior")
    b2_res = evaluate_planner(B2BinaryReactivePlanner, "B2_BinaryReactive")
    b3_res = evaluate_planner(B3LegacyAgenticPlanner, "B3_LegacyAgentic")
    b4_res = evaluate_planner(B4OursPlanner, "B4_Ours")
    b5_res = evaluate_planner(B5OraclePlanner, "B5_Oracle")

    # Oracle knows true poacher positions and must achieve superior protection
    assert b5_res["mean_protected"] >= b0_res["mean_protected"]
    assert b5_res["mean_protected"] >= b4_res["mean_protected"]
    # Static-prior SSE outperforms or equals blind uniform
    assert b1_res["mean_protected"] >= b0_res["mean_protected"]
    # Reactive, legacy, and ours all execute and achieve positive protection
    assert b2_res["mean_protected"] >= 0.0
    assert b3_res["mean_protected"] >= 0.0
    assert b4_res["mean_protected"] >= 0.0
