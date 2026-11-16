"""B8 Value-Greedy Patrol Planner (Ecological Conservation Baseline).

Non-game-theoretic heuristic baseline:
Greedily prioritizes target cells with the highest animal valuation / ecological prior.
Common benchmark in conservation robotics representing priority habitat patrolling.
"""

from __future__ import annotations

import numpy as np

from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B8ValueGreedyPlanner(BasePlanner):
    """B8: Purely value-greedy patrol allocation (no game-theoretic randomization)."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B8_value_greedy", rng=rng)

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = min(float(obs.budget), float(n))
        coverage = np.zeros(n, dtype=np.float64)

        # Sort cells by descending prior animal value
        values = obs.prior.copy()
        sorted_indices = np.argsort(-values)

        # Greedily allocate full budget to top cells
        full_units = int(np.floor(m))
        frac = m - float(full_units)

        for i in range(full_units):
            coverage[sorted_indices[i]] = 1.0

        if frac > 1e-6 and full_units < n:
            coverage[sorted_indices[full_units]] = frac

        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
