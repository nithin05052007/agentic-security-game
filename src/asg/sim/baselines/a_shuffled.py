"""A-Shuffled Planner: ASG with Variant A fed spatially scrambled detections.

Reference: Stage F1 Decisive Tests.
Takes real detections and shuffles their target cell locations across observed
cells, preserving their count and confidence scores, but destroying spatial signal.
Tests whether true spatial detection coordinates matter or if arbitrary activation suffices.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class AShuffledPlanner(BasePlanner):
    """ASG Variant A with spatially shuffled camera detections."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        if rng is not None:
            seq = np.random.SeedSequence(int(rng.integers(0, 2**62)))
            s_shuffle, s_asg = seq.spawn(2)
            self.shuffle_rng = np.random.default_rng(s_shuffle)
            asg_rng = np.random.default_rng(s_asg)
        else:
            self.shuffle_rng = np.random.default_rng(42)
            asg_rng = np.random.default_rng(43)
        super().__init__(name="A_shuffled", rng=self.shuffle_rng)
        self.underlying_asg = B4OursPlanner(variant_a=True, rng=asg_rng)

    def reset(self) -> None:
        self.underlying_asg.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        k = len(obs.human_detections)

        if k > 0:
            # Pick k random cells uniformly without replacement using independent shuffle RNG
            shuffled_cids = self.shuffle_rng.choice(n, size=min(k, n), replace=False)
            shuffled_human_dets = [
                (int(shuffled_cids[i]), obs.human_detections[i][1])
                for i in range(len(shuffled_cids))
            ]
        else:
            shuffled_human_dets = []

        shuffled_obs = SimObservation(
            step=obs.step,
            uav_positions=obs.uav_positions,
            observed_mask=obs.observed_mask,
            human_detections=shuffled_human_dets,
            animal_detections=obs.animal_detections,
            animal_values=obs.animal_values,
            grid=obs.grid,
            budget=obs.budget,
            true_poacher_cells=[],  # Never access or propagate ground truth
            animal_prior=obs.animal_prior,
        )
        return self.underlying_asg.plan(shuffled_obs)
