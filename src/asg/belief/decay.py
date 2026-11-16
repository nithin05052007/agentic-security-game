"""Legacy exponential decay belief baseline.

Implements the heuristic temporal decay model from legacy prototype
(legacy/temporal_sim.py), where belief decays geometrically by a constant factor
gamma per time-step and adds raw detection confidences:
    b(t) = gamma * b(t-1) + (1 - gamma) * b_0
Reference: SPEC §6.
"""

from __future__ import annotations

import numpy as np


class ExponentialDecayFilter:
    """Legacy exponential decay belief filter.

    Decays spatial risk beliefs by a constant multiplicative discount factor
    gamma in [0, 1]. Detections are incorporated either additively or by
    bounding from above.

    Attributes:
        num_cells: Number of cells N in the grid.
        gamma: Multiplicative retention factor (default 0.85).
        prior_floor: Baseline background risk b_0.
        state: Current 1D belief vector of shape (num_cells,).
    """

    def __init__(
        self,
        num_cells: int,
        gamma: float = 0.85,
        prior_floor: float | np.ndarray = 0.05,
        relax_to_prior: bool = True,
    ) -> None:
        """Initialize exponential decay filter.

        Args:
            num_cells: Total number of grid cells N.
            gamma: Decay factor in [0, 1].
            prior_floor: Baseline prior b_0 (scalar or vector of shape (N,)).
            relax_to_prior: If True, relaxes toward b_0: b = gamma*b + (1-gamma)*b_0.
                If False, strictly decays as b = gamma * b (legacy temporal_sim.py).
        """
        if num_cells <= 0:
            raise ValueError(f"num_cells must be positive, got {num_cells}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")

        self.num_cells = num_cells
        self.gamma = gamma
        self.relax_to_prior = relax_to_prior

        self.b0: np.ndarray
        if isinstance(prior_floor, (int, float)):
            self.b0 = np.full(num_cells, float(prior_floor), dtype=np.float64)
        else:
            self.b0 = np.array(prior_floor, dtype=np.float64)
            if self.b0.shape != (num_cells,):
                raise ValueError(f"prior_floor shape {self.b0.shape} must match (num_cells,)")

        self.state: np.ndarray = self.b0.copy()

    def reset(self) -> None:
        """Reset belief state to baseline prior b_0."""
        self.state = self.b0.copy()

    def predict(self) -> np.ndarray:
        """Execute prediction / temporal decay step.

        Returns:
            Updated belief state array of shape (num_cells,).
        """
        if self.relax_to_prior:
            self.state = np.asarray(
                self.gamma * self.state + (1.0 - self.gamma) * self.b0, dtype=np.float64
            )
        else:
            self.state = np.asarray(self.gamma * self.state, dtype=np.float64)
        return self.state.copy()

    def update(
        self,
        detections: list[tuple[int, float]],
        mode: str = "legacy_add",
    ) -> np.ndarray:
        """Incorporate detections into the belief state.

        Args:
            detections: List of tuples (cell_id, confidence) where cell_id in [0, N-1].
            mode: 'legacy_add' (clamps at 1.0) or 'max' (upper-bound replacement).

        Returns:
            Updated belief state array of shape (num_cells,).
        """
        for cid, conf in detections:
            if not (0 <= cid < self.num_cells):
                raise IndexError(f"cell_id {cid} out of range [0, {self.num_cells - 1}]")
            if mode == "legacy_add":
                self.state[cid] = min(1.0, self.state[cid] + conf)
            elif mode == "max":
                self.state[cid] = max(self.state[cid], min(1.0, conf))
            else:
                raise ValueError(f"Unknown update mode '{mode}'")

        return self.state.copy()

    def step(
        self,
        detections: list[tuple[int, float]] | None = None,
        mode: str = "legacy_add",
    ) -> np.ndarray:
        """Run predict step followed by update step."""
        self.predict()
        if detections:
            self.update(detections, mode=mode)
        return self.state.copy()
