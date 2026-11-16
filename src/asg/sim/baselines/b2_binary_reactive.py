"""B2 Binary Reactive Patrol Planner (GUARDSS-style reimplementation).

Thresholds raw detector outputs at confidence tau_bin. Flushes patrol resources
reactively to flagged cells, allocating remaining budget uniformly.
Reference: SPEC §9.
"""

from __future__ import annotations

import numpy as np

from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.base import BasePlanner, SimObservation


class B2BinaryReactivePlanner(BasePlanner):
    """B2: Binary reactive thresholding planner."""

    def __init__(
        self,
        tau_bin: float = 0.30,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name="B2_binary_reactive", rng=rng)
        self.tau_bin = tau_bin

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = obs.budget
        coverage = np.zeros(n, dtype=np.float64)

        # Find cells with human detections above tau_bin
        flagged_cells: list[int] = []
        for cid, conf in obs.human_detections:
            if conf >= self.tau_bin and cid not in flagged_cells:
                flagged_cells.append(cid)

        k = len(flagged_cells)
        if k > 0:
            alloc_per_cell = min(1.0, m / float(k))
            for cid in flagged_cells:
                coverage[cid] = alloc_per_cell

            # Distribute remaining budget according to base ecological prior
            rem_budget = max(0.0, m - float(np.sum(coverage)))
            unflagged_count = n - k
            if rem_budget > 0.0 and unflagged_count > 0:
                unflagged_prior = np.array(
                    [obs.prior[i] if i not in flagged_cells else 0.0 for i in range(n)]
                )
                tot_p = float(np.sum(unflagged_prior))
                if tot_p > 0:
                    coverage += np.clip(rem_budget * (unflagged_prior / tot_p), 0.0, 1.0)
                else:
                    rem_per_cell = rem_budget / float(unflagged_count)
                    for cid in range(n):
                        if cid not in flagged_cells:
                            coverage[cid] = min(1.0, rem_per_cell)
        else:
            # No detections above threshold: allocate according to ecological prior
            tot_p = float(np.sum(obs.prior))
            if tot_p > 0:
                coverage[:] = np.clip(m * (obs.prior / tot_p), 0.0, 1.0)
            else:
                coverage.fill(min(1.0, m / float(n)))

        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
