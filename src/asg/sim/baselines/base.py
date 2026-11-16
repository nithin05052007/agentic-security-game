"""Base abstract interface for patrol planning agents (B0–B5).

Reference: SPEC §9, TASKS Phase 5.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from asg.belief.grid_mapping import GridSpec


@dataclass
class SimObservation:
    """Observation passed to a patrol planner at each simulation step."""

    step: int
    uav_positions: np.ndarray
    observed_mask: np.ndarray
    human_detections: list[tuple[int, float]]
    animal_detections: list[tuple[int, float]]
    animal_values: np.ndarray
    grid: GridSpec
    budget: float
    true_poacher_cells: list[int]  # Accessible only to Oracle baseline B5
    animal_prior: np.ndarray | None = None  # Historical ecological baseline prior

    @property
    def prior(self) -> np.ndarray:
        """Return ecological prior map (accessible to all baselines)."""
        return self.animal_prior if self.animal_prior is not None else self.animal_values


class BasePlanner(ABC):
    """Abstract base class for all anti-poaching patrol planners."""

    def __init__(self, name: str, rng: np.random.Generator | None = None) -> None:
        self.name = name
        self.rng = rng if rng is not None else np.random.default_rng(42)

    def reset(self) -> None:  # noqa: B027
        """Reset internal memory/state at episode start."""
        pass

    @abstractmethod
    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        """Compute mixed strategy coverage and sampled pure action.

        Args:
            obs: Current simulation step observation.

        Returns:
            Tuple of (coverage_vector, realised_patrol) where:
                coverage_vector: x in [0, 1]^N with sum(x) <= m
                realised_patrol: binary action A in {0, 1}^N with sum(A) <= ceil(m)
        """
        raise NotImplementedError
