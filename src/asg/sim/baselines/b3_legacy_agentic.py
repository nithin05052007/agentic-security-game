"""B3 Legacy Agentic Prototype Planner.

Re-implements the original uncalibrated prototype pipeline:
1. Raw uncalibrated detection confidences.
2. Heuristic exponential decay filter (gamma = 0.85, legacy additive update).
3. Zero-sum minimax LP from legacy/temporal_sim.py.
Reference: SPEC §9, legacy/temporal_sim.py.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from asg.belief.decay import ExponentialDecayFilter
from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B3LegacyAgenticPlanner(BasePlanner):
    """B3: Legacy prototype pipeline baseline."""

    def __init__(
        self,
        gamma: float = 0.85,
        b0: float = 0.05,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name="B3_legacy_agentic", rng=rng)
        self.gamma = gamma
        self.b0 = b0
        self.decay_filter: ExponentialDecayFilter | None = None

    def reset(self) -> None:
        if self.decay_filter is not None:
            self.decay_filter.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = obs.budget

        if self.decay_filter is None or self.decay_filter.num_cells != n:
            self.decay_filter = ExponentialDecayFilter(
                num_cells=n, gamma=self.gamma, prior_floor=self.b0, relax_to_prior=False
            )

        # Step legacy decay filter with raw detections
        self.decay_filter.predict()
        if len(obs.human_detections) > 0:
            self.decay_filter.update(obs.human_detections, mode="legacy_add")

        risk = self.decay_filter.state.copy()
        # Weight risk by ecological animal prior
        effective_risk = risk * obs.prior

        # Solve legacy minimax LP via HiGHS:
        # max U s.t. U <= x_i * (1 - r_i) - (1 - x_i) * r_i = x_i - r_i
        # <=> U - x_i <= -r_i for all i
        # sum x_i <= m, 0 <= x_i <= 1
        # Variables: [x_0, ..., x_{n-1}, U]
        c = np.zeros(n + 1)
        c[-1] = -1.0  # Maximize U

        a_ub = np.zeros((n + 1, n + 1))
        b_ub = np.zeros(n + 1)

        for i in range(n):
            a_ub[i, i] = -1.0  # -x_i
            a_ub[i, -1] = 1.0  # +U
            b_ub[i] = -effective_risk[i]

        # Budget constraint: sum x_i <= m
        a_ub[-1, :n] = 1.0
        b_ub[-1] = m

        bounds = [(0.0, 1.0) for _ in range(n)] + [(-np.inf, np.inf)]
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if res.success:
            coverage = np.clip(res.x[:n], 0.0, 1.0)
            tot = float(np.sum(coverage))
            if tot > m and tot > 0:
                coverage *= m / tot
        else:
            coverage = np.full(n, m / float(n))

        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
