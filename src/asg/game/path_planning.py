"""Path-feasible patrol route planning with UAV battery and kinematic constraints.

Implements SPEC §7.6:
- Velocity limits and time-expanded spatial connectivity.
- Finite battery endurance, avionics drain, and motion power consumption.
- Depot launch, patrol coverage maximization, and guaranteed return-to-base (RTB).
- Receding-horizon online controller for closed-loop simulator integration.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UAVKinematicsConfig:
    """Kinematic and battery specifications for a patrol UAV.

    Attributes:
        grid_shape: (H, W) reserve grid dimensions.
        depot: (row, col) coordinates of base station / launch pad.
        max_step_distance: Maximum travel distance per step in grid units (Chebyshev or Euclidean).
        battery_capacity: Total usable battery units (e.g., 100.0).
        base_drain_per_step: Energy consumption per step for avionics/hovering.
        motion_drain_per_unit_dist: Energy consumption per unit distance moved.
        safety_reserve_factor: Multiplier on return energy required before forcing RTB.
    """

    grid_shape: tuple[int, int] = (10, 10)
    depot: tuple[int, int] = (0, 0)
    max_step_distance: float = 1.42  # Allows diagonal adjacent steps (sqrt(2))
    battery_capacity: float = 100.0
    base_drain_per_step: float = 1.0
    motion_drain_per_unit_dist: float = 3.0
    safety_reserve_factor: float = 1.25


def step_energy_cost(
    u: tuple[int, int],
    v: tuple[int, int],
    config: UAVKinematicsConfig,
) -> float:
    """Compute the battery energy consumed moving from cell u to cell v.

    Args:
        u: Starting (row, col).
        v: Destination (row, col).
        config: UAV kinematic configuration.

    Returns:
        Energy cost in battery units.
    """
    dr = float(v[0] - u[0])
    dc = float(v[1] - u[1])
    dist = math.sqrt(dr * dr + dc * dc)
    return config.base_drain_per_step + config.motion_drain_per_unit_dist * dist


def min_energy_to_finish_tour(
    pos: tuple[int, int],
    steps_remaining: int,
    config: UAVKinematicsConfig,
) -> float:
    """Compute minimum energy required to survive steps_remaining and reach depot.

    Args:
        pos: Current (row, col).
        steps_remaining: Number of time steps until the tour terminates at depot.
        config: UAV kinematic configuration.

    Returns:
        Minimum energy units required.
    """
    dr = abs(pos[0] - config.depot[0])
    dc = abs(pos[1] - config.depot[1])
    diag = min(dr, dc)
    straight = max(dr, dc) - diag
    min_dist = float(diag) * math.sqrt(2.0) + float(straight) * 1.0
    motion_energy = config.motion_drain_per_unit_dist * min_dist
    base_energy = float(steps_remaining) * config.base_drain_per_step
    return base_energy + motion_energy


def min_energy_to_depot(
    pos: tuple[int, int],
    config: UAVKinematicsConfig,
) -> float:
    """Compute exact minimum energy required to travel from pos directly to depot.

    Args:
        pos: Current (row, col).
        config: UAV kinematic configuration.

    Returns:
        Exact minimum energy units to reach depot.
    """
    dr = abs(pos[0] - config.depot[0])
    dc = abs(pos[1] - config.depot[1])
    steps = max(dr, dc)
    return min_energy_to_finish_tour(pos, steps, config)


def get_admissible_neighbors(
    pos: tuple[int, int],
    config: UAVKinematicsConfig,
) -> list[tuple[int, int]]:
    """Return all valid adjacent grid cells within kinematic velocity limits.

    Args:
        pos: Current (row, col).
        config: UAV kinematic configuration.

    Returns:
        List of accessible (row, col) neighbors including hover in place.
    """
    h, w = config.grid_shape
    r, c = pos
    neighbors: list[tuple[int, int]] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                dist = math.sqrt(float(dr * dr + dc * dc))
                if dist <= config.max_step_distance + 1e-6:
                    neighbors.append((nr, nc))
    return neighbors


def is_path_feasible(
    path: Sequence[tuple[int, int]],
    config: UAVKinematicsConfig,
    must_return_to_depot: bool = True,
) -> tuple[bool, str]:
    """Validate whether a flight path satisfies velocity and battery limits.

    Args:
        path: Sequence of (row, col) waypoints.
        config: UAV kinematic parameters.
        must_return_to_depot: Whether the path must terminate at config.depot.

    Returns:
        (is_valid, reason_string)
    """
    if not path:
        return False, "Path is empty"

    if path[0] != config.depot:
        return False, f"Path starts at {path[0]}, expected depot {config.depot}"

    current_battery = config.battery_capacity
    h, w = config.grid_shape

    for t in range(len(path) - 1):
        u = path[t]
        v = path[t + 1]

        # Bounds check
        if not (0 <= v[0] < h and 0 <= v[1] < w):
            return (
                False,
                f"Waypoint {v} at step {t + 1} is out of bounds (grid: {config.grid_shape})",
            )

        # Velocity check
        dr = float(v[0] - u[0])
        dc = float(v[1] - u[1])
        dist = math.sqrt(dr * dr + dc * dc)
        if dist > config.max_step_distance + 1e-6:
            return (
                False,
                f"Velocity violation between {u} and {v}: dist={dist:.3f} > max={config.max_step_distance}",
            )

        # Energy consumption
        cost = step_energy_cost(u, v, config)
        current_battery -= cost
        if current_battery < -1e-6:
            return False, f"Battery exhausted at step {t + 1}: remaining={current_battery:.2f}"

    if must_return_to_depot and path[-1] != config.depot:
        return False, f"Path ends at {path[-1]}, expected depot {config.depot}"

    return True, "Path is feasible and safe"


class RecedingHorizonPathController:
    """Online receding-horizon waypoint controller for continuous UAV patrol.

    Selects the next adjacent waypoint that maximizes target coverage / belief
    while strictly preserving a battery reserve sufficient to return safely to the depot.
    """

    def __init__(self, config: UAVKinematicsConfig | None = None) -> None:
        """Initialize controller with kinematic specifications."""
        self.config = config or UAVKinematicsConfig()
        self.pos: tuple[int, int] = self.config.depot
        self.battery: float = self.config.battery_capacity
        self.is_returning_to_base: bool = False
        self.visited_history: list[tuple[int, int]] = [self.pos]

    def reset(self) -> None:
        """Reset UAV to depot with full battery."""
        self.pos = self.config.depot
        self.battery = self.config.battery_capacity
        self.is_returning_to_base = False
        self.visited_history = [self.pos]

    def step(self, target_coverage: np.ndarray) -> tuple[int, int]:
        """Compute the next waypoint given spatial target coverage/belief.

        Args:
            target_coverage: 2D array of target coverage or wildlife value (H, W).

        Returns:
            Next (row, col) coordinate to visit.
        """
        # If at depot and battery is depleted, recharge
        if self.pos == self.config.depot and self.battery < self.config.battery_capacity:
            self.battery = self.config.battery_capacity
            self.is_returning_to_base = False

        neighbors = get_admissible_neighbors(self.pos, self.config)

        # Check if we must trigger Return-To-Base
        req_energy_now = min_energy_to_depot(self.pos, self.config)
        safe_threshold = (
            req_energy_now * self.config.safety_reserve_factor + self.config.base_drain_per_step
        )

        if self.battery <= safe_threshold and self.pos != self.config.depot:
            self.is_returning_to_base = True

        best_next: tuple[int, int] = self.pos
        best_score = -float("inf")

        if self.is_returning_to_base:
            # RTB mode: choose neighbor minimizing distance to depot that is battery feasible
            min_dist_to_depot = float("inf")
            for nb in neighbors:
                cost = step_energy_cost(self.pos, nb, self.config)
                if self.battery - cost >= 0.0:
                    dr = abs(nb[0] - self.config.depot[0])
                    dc = abs(nb[1] - self.config.depot[1])
                    dist = math.sqrt(float(dr * dr + dc * dc))
                    if dist < min_dist_to_depot:
                        min_dist_to_depot = dist
                        best_next = nb
        else:
            # Exploration / Interdiction mode:
            # Select safe neighbor with highest target coverage score
            for nb in neighbors:
                cost = step_energy_cost(self.pos, nb, self.config)
                rem_battery = self.battery - cost
                req_energy_from_nb = min_energy_to_depot(nb, self.config)
                is_safe = rem_battery >= req_energy_from_nb * self.config.safety_reserve_factor

                if is_safe:
                    score = float(target_coverage[nb[0], nb[1]])
                    # Small penalty for hovering in place unless already at a prime target
                    if nb == self.pos:
                        score -= 0.05
                    # Small bonus for unvisited recent cells to encourage coverage spread
                    if nb in self.visited_history[-5:]:
                        score -= 0.10

                    if score > best_score:
                        best_score = score
                        best_next = nb

            # If no neighbor is safe to explore, force RTB
            if best_score == -float("inf"):
                self.is_returning_to_base = True
                return self.step(target_coverage)

        # Apply transition
        cost = step_energy_cost(self.pos, best_next, self.config)
        self.battery = max(0.0, self.battery - cost)
        self.pos = best_next
        self.visited_history.append(self.pos)

        return self.pos


class TimeExpandedTourPlanner:
    """Plans a finite-horizon battery-feasible closed patrol tour over a grid.

    Maximizes alignment with target coverage vector c* while ensuring
    guaranteed return to depot within horizon T steps.
    """

    def __init__(self, config: UAVKinematicsConfig | None = None) -> None:
        """Initialize tour planner with kinematics."""
        self.config = config or UAVKinematicsConfig()

    def plan_tour(
        self,
        coverage_grid: np.ndarray,
        horizon: int = 16,
    ) -> list[tuple[int, int]]:
        """Compute an energy-feasible patrol tour of length `horizon`.

        Args:
            coverage_grid: 2D array (H, W) of target weights / Stackelberg coverage.
            horizon: Number of time steps in the tour (must be >= 2).

        Returns:
            List of (row, col) waypoints starting and ending at depot.
        """
        if horizon < 2:
            return [self.config.depot]

        curr_pos = self.config.depot
        battery = self.config.battery_capacity
        tour: list[tuple[int, int]] = [curr_pos]

        for step_idx in range(horizon - 1):
            steps_after = horizon - 1 - (step_idx + 1)
            neighbors = get_admissible_neighbors(curr_pos, self.config)

            # Filter neighbors that can physically return to depot in remaining steps with non-negative battery
            valid_candidates: list[tuple[int, int]] = []
            for nb in neighbors:
                dr = abs(nb[0] - self.config.depot[0])
                dc = abs(nb[1] - self.config.depot[1])
                dist_steps = max(dr, dc)
                if dist_steps <= steps_after:
                    cost = step_energy_cost(curr_pos, nb, self.config)
                    rem_battery = battery - cost
                    req_energy = min_energy_to_finish_tour(nb, steps_after, self.config)
                    if rem_battery >= req_energy - 1e-6:
                        valid_candidates.append(nb)

            # If no candidate can complete the full remaining tour, step directly toward depot
            if not valid_candidates:
                min_dist = float("inf")
                best_cand = curr_pos
                for nb in neighbors:
                    dr = abs(nb[0] - self.config.depot[0])
                    dc = abs(nb[1] - self.config.depot[1])
                    dist = math.sqrt(float(dr * dr + dc * dc))
                    if dist < min_dist:
                        min_dist = dist
                        best_cand = nb
                valid_candidates = [best_cand]

            # Choose valid candidate maximizing coverage score
            best_nb = valid_candidates[0]
            best_score = -float("inf")
            for cand in valid_candidates:
                score = float(coverage_grid[cand[0], cand[1]])
                # Slight penalty for hovering unless at depot at the end
                if cand == curr_pos and steps_after > 0:
                    score -= 0.05
                # Spread coverage: small penalty if visited recently
                if cand in tour[-4:]:
                    score -= 0.10

                if score > best_score:
                    best_score = score
                    best_nb = cand

            cost = step_energy_cost(curr_pos, best_nb, self.config)
            battery = max(0.0, battery - cost)
            curr_pos = best_nb
            tour.append(curr_pos)

        return tour
