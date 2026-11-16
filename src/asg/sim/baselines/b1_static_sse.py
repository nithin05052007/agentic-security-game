"""B1 Static-Prior Stackelberg Security Game Planner (PAWS-style reimplementation).

Solves Strong Stackelberg Equilibrium once on fixed historical baseline priors
(b0, v0) and commits to that fixed strategy throughout the episode.
Reference: SPEC §9.
"""

from __future__ import annotations

import numpy as np

from asg.game.origami import solve_origami
from asg.game.payoffs import build_security_game_payoffs
from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B1StaticPriorSSEPlanner(BasePlanner):
    """B1: Static-prior SSE planner."""

    def __init__(
        self,
        b0: float = 0.05,
        v0: float = 0.20,
        variant_a: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        name = "B1_static_prior_sse_varA" if variant_a else "B1_static_prior_sse"
        super().__init__(name=name, rng=rng)
        self.b0_val = b0
        self.v0_val = v0
        self.variant_a = variant_a
        self._cached_coverage: np.ndarray | None = None

    def reset(self) -> None:
        self._cached_coverage = None

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        if self._cached_coverage is None or len(self._cached_coverage) != obs.grid.num_cells:
            n = obs.grid.num_cells
            b_prior = np.full(n, self.b0_val, dtype=np.float64)
            # Use real ecological prior distribution
            v_prior = obs.prior.copy()

            payoffs = build_security_game_payoffs(
                animal_values=v_prior,
                threat_beliefs=b_prior,
                c_pen=1.0 if self.variant_a else 2.0,
                g_gain=1.0,
                variant_a=self.variant_a,
            )
            sol = solve_origami(payoffs, m=obs.budget)
            self._cached_coverage = sol.coverage

        coverage = self._cached_coverage.copy()
        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
