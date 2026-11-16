"""B0 Uniform Random Patrol Planner.

Allocates patrol resources uniformly across all N cells: x_i = m / N.
Reference: SPEC §9.
"""

from __future__ import annotations

import numpy as np

from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B0UniformPlanner(BasePlanner):
    """B0: Uniform random patrol allocation."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B0_uniform", rng=rng)

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = obs.budget
        coverage = np.full(n, min(1.0, m / float(n)), dtype=np.float64)
        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
