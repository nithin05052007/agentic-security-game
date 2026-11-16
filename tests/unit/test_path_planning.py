"""Unit tests for Phase 9: Path-Feasible Patrol Planning (SPEC §7.6)."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from asg.game.path_planning import (
    RecedingHorizonPathController,
    TimeExpandedTourPlanner,
    UAVKinematicsConfig,
    get_admissible_neighbors,
    is_path_feasible,
    min_energy_to_depot,
    step_energy_cost,
)


def test_kinematics_config_defaults() -> None:
    config = UAVKinematicsConfig()
    assert config.grid_shape == (10, 10)
    assert config.depot == (0, 0)
    assert config.battery_capacity == 100.0
    assert config.max_step_distance >= 1.414


def test_energy_cost_properties() -> None:
    config = UAVKinematicsConfig(base_drain_per_step=1.0, motion_drain_per_unit_dist=2.0)
    # Hovering cost
    hover_cost = step_energy_cost((2, 2), (2, 2), config)
    assert hover_cost == pytest.approx(1.0)

    # 1-step straight move
    move_cost = step_energy_cost((2, 2), (2, 3), config)
    assert move_cost == pytest.approx(1.0 + 2.0 * 1.0)

    # Diagonal move
    diag_cost = step_energy_cost((2, 2), (3, 3), config)
    assert diag_cost == pytest.approx(1.0 + 2.0 * math.sqrt(2.0))
    assert diag_cost > move_cost


def test_min_energy_to_depot() -> None:
    config = UAVKinematicsConfig(depot=(0, 0))
    # At depot, cost is 0
    assert min_energy_to_depot((0, 0), config) == pytest.approx(0.0)

    # Far cell
    energy = min_energy_to_depot((5, 5), config)
    assert energy > 0.0


def test_get_admissible_neighbors() -> None:
    config = UAVKinematicsConfig(grid_shape=(5, 5))
    # Corner
    corner_nbs = get_admissible_neighbors((0, 0), config)
    assert set(corner_nbs) == {(0, 0), (0, 1), (1, 0), (1, 1)}

    # Center
    center_nbs = get_admissible_neighbors((2, 2), config)
    assert len(center_nbs) == 9  # 8 surrounding + self


def test_is_path_feasible_valid_and_invalid() -> None:
    config = UAVKinematicsConfig(battery_capacity=50.0, depot=(0, 0))

    # Valid closed tour
    valid_tour = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]
    valid, msg = is_path_feasible(valid_tour, config)
    assert valid, msg

    # Invalid: does not start at depot
    invalid_start = [(1, 1), (1, 0), (0, 0)]
    valid, msg = is_path_feasible(invalid_start, config)
    assert not valid
    assert "starts at" in msg

    # Invalid: speed violation (jumps from (0,0) to (3,3))
    jump_tour = [(0, 0), (3, 3), (0, 0)]
    valid, msg = is_path_feasible(jump_tour, config)
    assert not valid
    assert "Velocity violation" in msg

    # Invalid: battery exhaustion
    low_battery_config = UAVKinematicsConfig(battery_capacity=2.0, depot=(0, 0))
    valid, msg = is_path_feasible(valid_tour, low_battery_config)
    assert not valid
    assert "Battery exhausted" in msg


def test_receding_horizon_controller_safety_invariants() -> None:
    config = UAVKinematicsConfig(
        grid_shape=(6, 6),
        depot=(0, 0),
        battery_capacity=40.0,
        safety_reserve_factor=1.2,
    )
    controller = RecedingHorizonPathController(config)
    controller.reset()

    # Create dummy dynamic target coverage
    np.random.seed(42)
    grid = np.zeros((6, 6))
    grid[3, 3] = 1.0
    grid[4, 2] = 0.8

    path = [controller.pos]
    for _ in range(40):
        pos = controller.step(grid)
        path.append(pos)
        # Invariant 1: Battery non-negative
        assert controller.battery >= 0.0, f"Battery went negative: {controller.battery}"
        # Invariant 2: Within grid
        assert 0 <= pos[0] < 6 and 0 <= pos[1] < 6

    # Invariant 3: Velocity constraint at every step
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        dr = abs(v[0] - u[0])
        dc = abs(v[1] - u[1])
        assert dr <= 1 and dc <= 1, f"Velocity jump between {u} and {v}"


def test_time_expanded_tour_planner_generates_feasible_tour() -> None:
    config = UAVKinematicsConfig(
        grid_shape=(8, 8),
        depot=(0, 0),
        battery_capacity=100.0,
    )
    planner = TimeExpandedTourPlanner(config)

    # Heatmap with high value in sector (2, 2)
    grid = np.zeros((8, 8))
    grid[2, 2] = 1.0
    grid[2, 3] = 0.8
    grid[3, 2] = 0.7

    tour = planner.plan_tour(grid, horizon=14)
    assert len(tour) == 14
    assert tour[0] == config.depot
    assert tour[-1] == config.depot

    valid, msg = is_path_feasible(tour, config)
    assert valid, msg

    # Check that high-value region (2, 2) is approached
    visited = set(tour)
    target_visited = any(abs(r - 2) <= 1 and abs(c - 2) <= 1 for (r, c) in visited)
    assert target_visited, f"Tour {tour} failed to approach target around (2, 2)"


@settings(max_examples=25, deadline=5000)
@given(
    h=st.integers(min_value=5, max_value=10),
    w=st.integers(min_value=5, max_value=10),
    horizon=st.integers(min_value=6, max_value=20),
    battery=st.floats(min_value=60.0, max_value=150.0),
)
def test_hypothesis_path_feasibility_invariants(
    h: int,
    w: int,
    horizon: int,
    battery: float,
) -> None:
    depot = (0, 0)
    config = UAVKinematicsConfig(
        grid_shape=(h, w),
        depot=depot,
        battery_capacity=battery,
    )
    planner = TimeExpandedTourPlanner(config)
    rng = np.random.default_rng(42)
    grid = rng.uniform(0.0, 1.0, size=(h, w))

    tour = planner.plan_tour(grid, horizon=horizon)

    assert len(tour) == horizon
    assert tour[0] == depot
    assert tour[-1] == depot

    valid, reason = is_path_feasible(tour, config)
    assert valid, f"Hypothesis property failed: {reason}"


def test_b6_path_feasible_planner_closed_loop_sim() -> None:
    from asg.sim.baselines.b6_path_feasible import B6PathFeasiblePlanner
    from asg.sim.baselines.base import SimObservation
    from asg.sim.env import GreenSecurityEnv

    env = GreenSecurityEnv(
        grid_height=6,
        grid_width=6,
        num_uavs=1,
        budget=1.0,
        noise_sigma=0.0,
        seed=101,
    )
    obs_dict, _ = env.reset()

    planner = B6PathFeasiblePlanner(
        kinematics_config=UAVKinematicsConfig(
            grid_shape=(6, 6), depot=(0, 0), battery_capacity=50.0
        ),
        rng=np.random.default_rng(101),
    )
    planner.reset()

    positions: list[tuple[int, int]] = []
    for step_num in range(25):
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
        assert np.sum(action) == 1.0, "Expected exactly 1 cell covered"
        active_cid = int(np.argmax(action))
        r, c = active_cid // 6, active_cid % 6
        positions.append((r, c))

        obs_dict, reward, done, _, info = env.step_with_patrol(coverage, action)
        if done:
            break

    # Verify physical continuity of the flight
    assert len(positions) == 25
    for i in range(len(positions) - 1):
        u, v = positions[i], positions[i + 1]
        dr = abs(v[0] - u[0])
        dc = abs(v[1] - u[1])
        assert dr <= 1 and dc <= 1, f"Discontinuous flight jump between {u} and {v}"

    # Verify battery health
    for b in planner.battery_history:
        assert b >= 0.0, f"Battery went below 0: {b}"
