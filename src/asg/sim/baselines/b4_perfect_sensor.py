"""B4-PerfectSensor: ASG with an idealized noiseless thermal sensor.

Step 3 / Step 4 Diagnostic Baseline:
Feed ASG exact poacher positions within the UAV FoV with 100% sensitivity,
zero false alarms, and high confidence (0.99).
Allows isolating whether the perception error or the game/payoff pipeline
is the bottleneck.
"""

from __future__ import annotations

import numpy as np

from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class B4PerfectSensorPlanner(BasePlanner):
    """B4 with idealized perfect perception inside UAV FoV."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        super().__init__(name="B4_perfect_sensor", rng=rng)
        self.underlying_asg = B4OursPlanner(solver_type="origami", rng=rng)

    def reset(self) -> None:
        self.underlying_asg.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        # Formulate perfect detections: any true poacher inside observed FoV is detected with 100% confidence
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
