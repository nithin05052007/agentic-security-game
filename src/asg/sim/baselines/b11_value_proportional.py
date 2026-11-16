"""B11 Value-Proportional Planner: Coverage proportional to animal value v_i.

Reference: Stage F1 Decisive Tests.
Tests whether allocating patrol coverage proportional to animal value
is as good as the Strong Stackelberg Equilibrium (SSE).
"""

from __future__ import annotations

import numpy as np

from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B11ValueProportionalPlanner(BasePlanner):
    """B11: Value-proportional patrol allocation."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B11_value_proportional", rng=rng)

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = min(float(obs.budget), float(n))

        values = obs.animal_values.copy()
        tot = float(np.sum(values))
        if tot > 0:
            coverage = np.clip(m * (values / tot), 0.0, 1.0)
        else:
            coverage = np.full(n, m / float(n), dtype=np.float64)

        # Exact budget normalization
        cov_sum = float(np.sum(coverage))
        if cov_sum > m and cov_sum > 0:
            coverage *= m / cov_sum

        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
