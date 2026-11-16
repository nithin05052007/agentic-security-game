"""Episode and step evaluation metrics for security game simulation.

Calculates the formal evaluation criteria specified in SPEC §8:
- Fraction of animal value protected (primary evaluation metric).
- Intercepted vs succeeded attacks.
- Mean time-to-first-detection.
- Mean time-to-intercept.
- False-alarm patrol waste.
- Defender cumulative utility.
- Planner solve latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpisodeMetricsTracker:
    """Accumulates and computes simulation evaluation metrics."""

    total_attacks_attempted: int = 0
    attacks_prevented: int = 0
    attacks_succeeded: int = 0
    value_destroyed: float = 0.0
    value_protected: float = 0.0
    detection_latencies: list[int] = field(default_factory=list)
    intercept_latencies: list[int] = field(default_factory=list)
    patrol_steps_total: int = 0
    patrol_steps_wasted: int = 0
    cumulative_utility: float = 0.0
    solve_latencies_ms: list[float] = field(default_factory=list)

    def record_attack_outcome(
        self,
        was_intercepted: bool,
        target_value: float,
        latency_intercept: int | None = None,
    ) -> None:
        """Record an attempted attack outcome."""
        self.total_attacks_attempted += 1
        if was_intercepted:
            self.attacks_prevented += 1
            self.value_protected += target_value
            if latency_intercept is not None:
                self.intercept_latencies.append(latency_intercept)
        else:
            self.attacks_succeeded += 1
            self.value_destroyed += target_value

    def record_first_detection(self, latency: int) -> None:
        """Record detection latency for an intruder."""
        self.detection_latencies.append(latency)

    def record_patrol_allocation(
        self,
        realised_patrol: np.ndarray,
        poacher_cells: list[int],
    ) -> None:
        """Record patrol efficiency and false alarm waste."""
        patrol_cells = np.where(realised_patrol > 0.5)[0]
        poacher_set = set(poacher_cells)

        self.patrol_steps_total += len(patrol_cells)
        for cid in patrol_cells:
            if cid not in poacher_set:
                self.patrol_steps_wasted += 1

    def record_step_utility(self, utility: float, solve_time_ms: float) -> None:
        """Record defender utility and planner latency for the step."""
        self.cumulative_utility += utility
        self.solve_latencies_ms.append(solve_time_ms)

    def compute_summary(self) -> dict[str, Any]:
        """Compute final aggregated episode metrics."""
        total_val = self.value_protected + self.value_destroyed
        val_protected_ratio = float(self.value_protected / total_val) if total_val > 0.0 else 1.0

        mean_det_lat = (
            float(np.mean(self.detection_latencies)) if len(self.detection_latencies) > 0 else 0.0
        )
        mean_int_lat = (
            float(np.mean(self.intercept_latencies)) if len(self.intercept_latencies) > 0 else 0.0
        )
        waste_ratio = (
            float(self.patrol_steps_wasted / self.patrol_steps_total)
            if self.patrol_steps_total > 0
            else 0.0
        )
        mean_solve_ms = (
            float(np.mean(self.solve_latencies_ms)) if len(self.solve_latencies_ms) > 0 else 0.0
        )

        return {
            "fraction_value_protected": round(val_protected_ratio, 4),
            "attacks_prevented": self.attacks_prevented,
            "attacks_succeeded": self.attacks_succeeded,
            "total_attacks": self.total_attacks_attempted,
            "value_protected": round(self.value_protected, 3),
            "value_destroyed": round(self.value_destroyed, 3),
            "mean_time_to_first_detection": round(mean_det_lat, 2),
            "mean_time_to_intercept": round(mean_int_lat, 2),
            "patrol_waste_ratio": round(waste_ratio, 4),
            "patrol_steps_total": self.patrol_steps_total,
            "cumulative_defender_utility": round(self.cumulative_utility, 3),
            "mean_solve_latency_ms": round(mean_solve_ms, 2),
        }
