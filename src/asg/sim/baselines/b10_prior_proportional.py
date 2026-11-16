"""B10 Prior-Proportional Planner: Coverage proportional to ecological prior pi_0.

Reference: Stage F1 Decisive Tests.
Tests whether a simple rule allocating patrol coverage proportional to the
static habitat prior pi_0 is as good as the Strong Stackelberg Equilibrium (SSE).
"""

from __future__ import annotations

import numpy as np

from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B10PriorProportionalPlanner(BasePlanner):
    """B10: Prior-proportional patrol allocation."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B10_prior_proportional", rng=rng)

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = min(float(obs.budget), float(n))

        prior = obs.prior.copy()
        tot = float(np.sum(prior))
        if tot > 0:
            coverage = np.clip(m * (prior / tot), 0.0, 1.0)
        else:
            coverage = np.full(n, m / float(n), dtype=np.float64)

        # Exact budget normalization
        cov_sum = float(np.sum(coverage))
        if cov_sum > m and cov_sum > 0:
            coverage *= m / cov_sum

        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
