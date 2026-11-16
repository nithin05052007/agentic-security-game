"""B5 Oracle Patrol Planner (Upper Bound).

Has omniscient access to true poacher ground-truth coordinates.
Directly covers active poacher cells, assigning any remaining patrol resources
to the highest wildlife-density targets.
Reference: SPEC §8, SPEC §9.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.base import BasePlanner, SimObservation


class B5OraclePlanner(BasePlanner):
    """B5 Oracle: Perfect knowledge upper-bound planner."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B5_oracle", rng=rng)

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = obs.budget
        coverage = np.zeros(n, dtype=np.float64)
        action = np.zeros(n, dtype=np.float64)

        active_cells = list(set(obs.true_poacher_cells))
        rem_m = int(np.floor(m))

        # Directly intercept active poachers
        for cid in active_cells:
            if rem_m > 0 and 0 <= cid < n:
                coverage[cid] = 1.0
                action[cid] = 1.0
                rem_m -= 1

        # If budget remains, protect highest value animals
        if rem_m > 0:
            uncovered_cids = [i for i in range(n) if action[i] == 0.0]
            # Sort by animal value descending
            sorted_by_val = sorted(
                uncovered_cids, key=lambda i: float(obs.animal_values[i]), reverse=True
            )
            for cid in sorted_by_val[:rem_m]:
                coverage[cid] = 1.0
                action[cid] = 1.0

        return coverage, action
