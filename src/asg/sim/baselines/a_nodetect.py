"""A-NoDetect Planner: ASG with Variant A payoffs and camera sightings stripped.

Reference: Stage F1 Decisive Tests.
Directly measures the marginal value added by camera sightings when payoff
modeling is held constant at Variant A (Ra = v).
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class ANoDetectPlanner(BasePlanner):
    """ASG Variant A with zero camera sightings."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="A_nodetect", rng=rng)
        self.underlying_asg = B4OursPlanner(variant_a=True, rng=rng)

    def reset(self) -> None:
        self.underlying_asg.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        blind_obs = SimObservation(
            step=obs.step,
            uav_positions=obs.uav_positions,
            observed_mask=obs.observed_mask,
            human_detections=[],
            animal_detections=obs.animal_detections,
            animal_values=obs.animal_values,
            grid=obs.grid,
            budget=obs.budget,
            true_poacher_cells=[],  # Never access or propagate ground truth
            animal_prior=obs.animal_prior,
        )
        return self.underlying_asg.plan(blind_obs)
