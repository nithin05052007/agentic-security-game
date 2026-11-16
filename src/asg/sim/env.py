"""Gymnasium-compliant Green Security Environment for anti-poaching patrol simulation.

Implements the formal evaluation environment specified in SPEC §8:
- 2D reserve grid with dynamic drifting wildlife concentrations.
- Poisson intruder arrivals traversing toward rational or SUQR targets.
- UAV sensor platforms observing footprints with empirical noise-conditioned detection.
- Complete episode metrics tracking (protected value, latencies, patrol waste).

Reference: SPEC §8.
"""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from asg.belief.grid_mapping import GridSpec, get_fov_mask
from asg.game.sampling import sample_comb_patrol
from asg.sim.attackers import AnimalField, AttackerPopulation
from asg.sim.baselines.base import SimObservation
from asg.sim.metrics import EpisodeMetricsTracker
from asg.sim.sensor import SensorModel


class GreenSecurityEnv(gym.Env):
    """Gymnasium environment simulating anti-poaching drone patrol and intruder games."""

    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(
        self,
        grid_height: int = 10,
        grid_width: int = 10,
        budget: float = 2.0,
        max_steps: int = 50,
        num_uavs: int = 2,
        uav_fov_radius: float = 0.35,
        noise_sigma: float = 0.0,
        arrival_rate: float = 0.25,
        attacker_type: Literal["rational", "suqr"] = "rational",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.grid = GridSpec(height=grid_height, width=grid_width)
        self.budget = float(budget)
        self.max_steps = max_steps
        self.num_uavs = num_uavs
        self.uav_fov_radius = uav_fov_radius
        self.noise_sigma = noise_sigma
        self.arrival_rate = arrival_rate
        self.attacker_type = attacker_type
        self.initial_seed = seed

        # Gymnasium Spaces
        n = self.grid.num_cells
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(n,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Dict(
            {
                "uav_positions": spaces.Box(
                    low=0.0, high=1.0, shape=(num_uavs, 2), dtype=np.float32
                ),
                "observed_mask": spaces.Box(low=0, high=1, shape=(n,), dtype=np.int8),
                "animal_values": spaces.Box(low=0.0, high=1.0, shape=(n,), dtype=np.float32),
                "animal_prior": spaces.Box(low=0.0, high=1.0, shape=(n,), dtype=np.float32),
                "step": spaces.Discrete(max_steps + 1),
            }
        )

        current_seed = (
            seed
            if seed is not None
            else (self.initial_seed if self.initial_seed is not None else 42)
        )
        ss = np.random.SeedSequence(current_seed)
        world_seed, attacker_seed, sensor_seed, env_seed = ss.spawn(4)
        self.world_rng = np.random.default_rng(world_seed)
        self.attacker_rng = np.random.default_rng(attacker_seed)
        self.sensor_rng = np.random.default_rng(sensor_seed)
        self.rng = np.random.default_rng(env_seed)
        self.current_step = 0
        self.uav_positions: np.ndarray = np.zeros((num_uavs, 2), dtype=np.float64)

        # Submodules with independent common-random-number streams
        self.animal_field = AnimalField(self.grid, rng=self.world_rng)
        self.static_animal_prior: np.ndarray = self.animal_field.static_prior.copy()
        self.attackers = AttackerPopulation(
            self.grid,
            arrival_rate=arrival_rate,
            attacker_type=attacker_type,
            rng=self.attacker_rng,
        )
        self.sensor = SensorModel(noise_sigma=noise_sigma, rng=self.sensor_rng)
        self.tracker = EpisodeMetricsTracker()

        # Cached latest step observation details
        self.latest_human_detections: list[tuple[int, float]] = []
        self.latest_animal_detections: list[tuple[int, float]] = []
        self.latest_animal_values: np.ndarray = np.zeros(n, dtype=np.float64)
        self.latest_observed_mask: np.ndarray = np.zeros(n, dtype=bool)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        current_seed = (
            seed
            if seed is not None
            else (self.initial_seed if self.initial_seed is not None else 42)
        )
        ss = np.random.SeedSequence(current_seed)
        world_seed, attacker_seed, sensor_seed, env_seed = ss.spawn(4)
        self.world_rng = np.random.default_rng(world_seed)
        self.attacker_rng = np.random.default_rng(attacker_seed)
        self.sensor_rng = np.random.default_rng(sensor_seed)
        self.rng = np.random.default_rng(env_seed)
        self.current_step = 0

        # Reset submodules with independent CRN streams
        self.animal_field = AnimalField(self.grid, rng=self.world_rng)
        self.static_animal_prior = self.animal_field.static_prior.copy()
        self.attackers = AttackerPopulation(
            self.grid,
            arrival_rate=self.arrival_rate,
            attacker_type=self.attacker_type,
            rng=self.attacker_rng,
        )
        self.sensor = SensorModel(noise_sigma=self.noise_sigma, rng=self.sensor_rng)
        self.tracker = EpisodeMetricsTracker()

        # Position UAVs across grid centers
        self.uav_positions = np.array([[0.3, 0.3], [0.7, 0.7]], dtype=np.float64)[: self.num_uavs]
        if len(self.uav_positions) < self.num_uavs:
            extra = self.rng.uniform(0.2, 0.8, size=(self.num_uavs - len(self.uav_positions), 2))
            self.uav_positions = np.vstack([self.uav_positions, extra])

        # Initial animal field
        self.latest_animal_values = self.animal_field.step()

        # Compute initial observation
        obs_dict, info = self._get_obs()
        return obs_dict, info

    def _get_fov_mask_combined(self) -> np.ndarray:
        """Combine circular FoV footprints of all UAVs."""
        n = self.grid.num_cells
        combined_mask = np.zeros(n, dtype=bool)
        for uav_pos in self.uav_positions:
            mask = get_fov_mask(
                uav_pos=(float(uav_pos[0]), float(uav_pos[1])),
                fov_radius=self.uav_fov_radius,
                grid=self.grid,
            )
            combined_mask = np.logical_or(combined_mask, mask)
        return combined_mask

    def get_sim_observation(self) -> SimObservation:
        """Get rich observation container for patrol planners."""
        poacher_cids = [p.row * self.grid.width + p.col for p in self.attackers.active_poachers]
        return SimObservation(
            step=self.current_step,
            uav_positions=self.uav_positions.copy(),
            observed_mask=self.latest_observed_mask.copy(),
            human_detections=list(self.latest_human_detections),
            animal_detections=list(self.latest_animal_detections),
            animal_values=self.latest_animal_values.copy(),
            grid=self.grid,
            budget=self.budget,
            true_poacher_cells=poacher_cids,
        )

    def _get_obs(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Construct standard Gymnasium observation dictionary."""
        self.latest_observed_mask = self._get_fov_mask_combined()

        poacher_cids = [p.row * self.grid.width + p.col for p in self.attackers.active_poachers]
        animal_cids = list(np.where(self.latest_animal_values > 0.4)[0])

        # Sensor emulation
        h_dets, a_dets = self.sensor.observe(
            observed_mask=self.latest_observed_mask,
            poacher_cells=poacher_cids,
            animal_cells=animal_cids,
        )
        self.latest_human_detections = h_dets
        self.latest_animal_detections = a_dets

        # Record first detections
        for p in self.attackers.active_poachers:
            cid = p.row * self.grid.width + p.col
            if p.first_detected_step is None and any(d[0] == cid for d in h_dets):
                p.first_detected_step = self.current_step
                lat = self.current_step - p.entry_step
                self.tracker.record_first_detection(lat)

        obs_dict = {
            "uav_positions": self.uav_positions.astype(np.float32),
            "observed_mask": self.latest_observed_mask.astype(np.int8),
            "animal_values": self.latest_animal_values.astype(np.float32),
            "animal_prior": self.static_animal_prior.astype(np.float32),
            "step": self.current_step,
        }
        info = {
            "active_poachers": len(self.attackers.active_poachers),
            "metrics": self.tracker.compute_summary(),
        }
        return obs_dict, info

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Advance the Gymnasium environment from a mixed coverage action.

        The action is the defender's marginal coverage vector. The environment
        samples the realized cell assignment, preserving the strategy visible to
        the attacker while using a discrete patrol for interception.
        """
        raw_coverage = np.asarray(action, dtype=np.float64)
        if raw_coverage.shape != (self.grid.num_cells,):
            raise ValueError(
                f"action shape {raw_coverage.shape} must match ({self.grid.num_cells},)"
            )
        if not np.all(np.isfinite(raw_coverage)):
            raise ValueError("action must contain only finite values")
        coverage = np.clip(raw_coverage, 0.0, 1.0)
        total_coverage = float(np.sum(coverage))
        if total_coverage > self.budget and total_coverage > 0.0:
            coverage *= self.budget / total_coverage
        coverage = self._validate_coverage(coverage)
        realised_patrol = sample_comb_patrol(coverage, rng=self.rng)
        return self._advance(coverage, realised_patrol)

    def step_with_patrol(
        self, coverage: np.ndarray, realised_patrol: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Advance using planned marginals and a separately sampled patrol action.

        Mixed-strategy planners sample their own action so their random stream remains
        independent of the environment. Route-feasible planners may instead return a
        physically reachable patrol that differs from marginal support. In both cases,
        attackers respond to ``coverage`` and interception uses ``realised_patrol``.
        """
        coverage_array = self._validate_coverage(coverage)
        patrol_array = np.asarray(realised_patrol, dtype=np.float64)
        if patrol_array.shape != (self.grid.num_cells,):
            raise ValueError(
                f"realised_patrol shape {patrol_array.shape} must match ({self.grid.num_cells},)"
            )
        if not np.all(np.isfinite(patrol_array)) or not np.all(
            np.isclose(patrol_array, 0.0) | np.isclose(patrol_array, 1.0)
        ):
            raise ValueError("realised_patrol must be a finite binary vector")
        if float(np.sum(patrol_array)) > np.ceil(self.budget) + 1e-9:
            raise ValueError("realised_patrol exceeds the available resource count")
        return self._advance(coverage_array, patrol_array)

    def _validate_coverage(self, coverage: np.ndarray) -> np.ndarray:
        """Validate and return feasible marginal coverage for the grid."""
        coverage_array = np.asarray(coverage, dtype=np.float64)
        if coverage_array.shape != (self.grid.num_cells,):
            raise ValueError(
                f"coverage shape {coverage_array.shape} must match ({self.grid.num_cells},)"
            )
        if not np.all(np.isfinite(coverage_array)):
            raise ValueError("coverage must contain only finite values")
        if np.any(coverage_array < -1e-9) or np.any(coverage_array > 1.0 + 1e-9):
            raise ValueError("coverage marginals must lie in [0, 1]")
        coverage_array = np.clip(coverage_array, 0.0, 1.0)
        total_coverage = float(np.sum(coverage_array))
        if total_coverage > self.budget + 1e-6:
            raise ValueError(
                f"coverage budget {total_coverage:.6g} exceeds available {self.budget:.6g}"
            )
        return coverage_array

    def _advance(
        self, coverage: np.ndarray, realised_patrol: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply a validated strategy and realized patrol to one simulation step."""
        self.current_step += 1

        # 1. Update wildlife concentration field (drift)
        self.latest_animal_values = self.animal_field.step()

        # 2. Advance attacker population
        intercepted, attacked = self.attackers.step(
            current_step=self.current_step,
            coverage=coverage,
            animal_values=self.latest_animal_values,
            realised_patrol=realised_patrol,
        )

        # 3. Track attack outcomes and calculate step reward
        step_reward = 0.0

        for p in intercepted:
            val = float(self.latest_animal_values[p.target_cell_id])
            lat_int = p.intercepted_step - p.entry_step if p.intercepted_step is not None else None
            self.tracker.record_attack_outcome(
                was_intercepted=True,
                target_value=val,
                latency_intercept=lat_int,
            )
            step_reward += val  # Protected value reward

        for p in attacked:
            val = float(self.latest_animal_values[p.target_cell_id])
            self.tracker.record_attack_outcome(
                was_intercepted=False,
                target_value=val,
            )
            step_reward -= val  # Destroyed value penalty

        # Record patrol efficiency
        active_poacher_cids = [
            p.row * self.grid.width + p.col for p in self.attackers.active_poachers
        ]
        self.tracker.record_patrol_allocation(
            realised_patrol=realised_patrol,
            poacher_cells=active_poacher_cids,
        )

        # UAV circular orbit patrol movement
        t_angle = self.current_step * 0.25
        self.uav_positions[0] = [
            0.5 + 0.3 * np.cos(t_angle),
            0.5 + 0.3 * np.sin(t_angle),
        ]
        if self.num_uavs > 1:
            self.uav_positions[1] = [
                0.5 + 0.3 * np.cos(t_angle + np.pi),
                0.5 + 0.3 * np.sin(t_angle + np.pi),
            ]

        # 4. Compute next observation
        obs_dict, info = self._get_obs()

        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False

        self.tracker.record_step_utility(step_reward, solve_time_ms=0.0)
        info["metrics"] = self.tracker.compute_summary()

        return obs_dict, float(step_reward), terminated, truncated, info

    def render(self) -> str | None:
        """Render ASCII representation of grid state."""
        h, w = self.grid.height, self.grid.width
        char_grid = np.full((h, w), ".", dtype=str)

        # UAV positions
        for _idx, uav in enumerate(self.uav_positions):
            r = int(np.clip(uav[1] * h, 0, h - 1))
            c = int(np.clip(uav[0] * w, 0, w - 1))
            char_grid[r, c] = "U"

        # Active poachers
        for p in self.attackers.active_poachers:
            char_grid[p.row, p.col] = "P"

        lines = ["+".join(["---"] * w)]
        for r in range(h):
            lines.append(" " + "  ".join(char_grid[r]) + " ")
        lines.append("+".join(["---"] * w))
        ansi_str = "\n".join(lines)
        return ansi_str
