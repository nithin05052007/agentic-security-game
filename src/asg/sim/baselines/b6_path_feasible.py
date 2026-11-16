"""B6 Path-Feasible Planner: Continuous UAV flight with battery & velocity constraints.

Implements SPEC §7.6:
- Converts game-theoretic Stackelberg coverage into continuous, kinematically valid paths.
- Respects maximum flight speed (Chebyshev step distance <= 1).
- Enforces battery depletion, reserve thresholds, and autonomous return-to-base (RTB).
"""

from __future__ import annotations

import numpy as np

from asg.game.path_planning import RecedingHorizonPathController, UAVKinematicsConfig
from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class B6PathFeasiblePlanner(BasePlanner):
    """B6: Path-Feasible Stackelberg Patrol Planner.

    Couples the Bayesian belief filter and ORIGAMI solver with an online
    receding-horizon path controller respecting UAV kinematics and battery endurance.
    """

    def __init__(
        self,
        kinematics_config: UAVKinematicsConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name="B6_path_feasible", rng=rng)
        self.kinematics_config = kinematics_config or UAVKinematicsConfig()
        self.game_planner = B4OursPlanner(solver_type="origami", rng=rng)
        self.controller = RecedingHorizonPathController(self.kinematics_config)
        self.flight_history: list[tuple[int, int]] = []
        self.battery_history: list[float] = []

    def reset(self) -> None:
        """Reset internal planner and UAV flight controller."""
        self.game_planner.reset()
        self.controller.reset()
        self.flight_history = [self.controller.pos]
        self.battery_history = [self.controller.battery]

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        """Compute next path-feasible patrol action.

        Args:
            obs: Current simulation observation.

        Returns:
            Tuple of (continuous_coverage, discrete_action) where discrete_action
            is a binary patrol vector (N,) with exactly the UAV's physically occupied cell active.
        """
        # 1. Compute game-theoretic continuous coverage via B4 pipeline
        coverage, _ = self.game_planner.plan(obs)

        # 2. Reshape marginal coverage to grid
        h, w = obs.grid.height, obs.grid.width
        coverage_2d = coverage.reshape((h, w))

        # 3. Step receding-horizon controller to get next adjacent cell
        next_pos = self.controller.step(coverage_2d)
        self.flight_history.append(next_pos)
        self.battery_history.append(self.controller.battery)

        # 4. Form discrete patrol vector
        cell_id = next_pos[0] * w + next_pos[1]
        action = np.zeros(h * w, dtype=np.float64)
        action[cell_id] = 1.0

        return coverage, action
