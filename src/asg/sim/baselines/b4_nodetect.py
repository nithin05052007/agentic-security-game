"""B4-NoDetect Ablation Planner: ASG with sensor detections disabled.

Ablation baseline requested in scientific review:
Isolates what the ASG Bayesian belief filter and ORIGAMI solver achieve
purely from prior relaxation and spatial diffusion without any real-time camera sightings.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class B4NoDetectPlanner(BasePlanner):
    """B4-NoDetect: ASG with camera detections stripped out."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B4_nodetect", rng=rng)
        self.underlying_asg = B4OursPlanner(solver_type="origami", rng=rng)

    def reset(self) -> None:
        self.underlying_asg.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        # Strip all detections to test pure prior + diffusion baseline
        blind_obs = SimObservation(
            step=obs.step,
            uav_positions=obs.uav_positions,
            observed_mask=obs.observed_mask,
            human_detections=[],
            animal_detections=[],
            animal_values=obs.animal_values,
            grid=obs.grid,
            budget=obs.budget,
            true_poacher_cells=[],  # Never access or propagate ground truth
            animal_prior=obs.animal_prior,
        )
        return self.underlying_asg.plan(blind_obs)
