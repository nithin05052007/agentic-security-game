"""A-Perfect Planner: ASG with Variant A payoffs and perfect detection in FoV.

Reference: Stage F1 Decisive Tests.
Feeds exact poacher locations within the UAV FoV with 100% confidence and
zero false alarms into the ASG Variant A pipeline.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class APerfectPlanner(BasePlanner):
    """ASG Variant A with perfect sensor inside FoV."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="A_perfect", rng=rng)
        self.underlying_asg = B4OursPlanner(variant_a=True, rng=rng)

    def reset(self) -> None:
        self.underlying_asg.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        perfect_human_dets: list[tuple[int, float]] = []
        for cid in obs.true_poacher_cells:
            if 0 <= cid < len(obs.observed_mask) and obs.observed_mask[cid]:
                perfect_human_dets.append((cid, 0.99))

        perfect_obs = SimObservation(
            step=obs.step,
            uav_positions=obs.uav_positions,
            observed_mask=obs.observed_mask,
            human_detections=perfect_human_dets,
            animal_detections=obs.animal_detections,
            animal_values=obs.animal_values,
            grid=obs.grid,
            budget=obs.budget,
            true_poacher_cells=obs.true_poacher_cells,
            animal_prior=obs.animal_prior,
        )
        return self.underlying_asg.plan(perfect_obs)
