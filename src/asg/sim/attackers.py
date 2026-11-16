"""Attacker and wildlife behavior models for reserve simulation.

Implements:
1. Dynamic animal concentration fields via drifting 2D Gaussian mixtures.
2. Mobile poacher agents arriving via boundary Poisson processes, traversing
   the reserve toward targets chosen via rational SSE or SUQR quantal response.

Reference: SPEC §7, SPEC §8.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np

from asg.belief.grid_mapping import GridSpec


class PoacherStatus(str, Enum):
    """Lifecycle status of a poacher agent."""

    IN_TRANSIT = "in_transit"
    INTERCEPTED = "intercepted"
    ATTACKED = "attacked"
    ESCAPED = "escaped"


@dataclass
class PoacherAgent:
    """Individual poacher threat agent moving across the reserve grid."""

    id: int
    row: int
    col: int
    target_row: int
    target_col: int
    target_cell_id: int
    entry_step: int
    status: PoacherStatus = PoacherStatus.IN_TRANSIT
    first_detected_step: int | None = None
    intercepted_step: int | None = None

    @property
    def current_cell_id(self) -> int:
        return self.row * 10 + self.col  # Grid-dependent helper


class AnimalField:
    """Dynamic wildlife concentration model using 2D drifting Gaussian mixtures."""

    def __init__(
        self,
        grid: GridSpec,
        num_clusters: int = 3,
        drift_sigma: float = 0.02,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.grid = grid
        self.num_clusters = num_clusters
        self.drift_sigma = drift_sigma
        self.rng = rng if rng is not None else np.random.default_rng(42)

        # Initialize cluster centers in [0, 1] x [0, 1]
        self.centers = self.rng.uniform(0.2, 0.8, size=(num_clusters, 2))
        self.spreads = self.rng.uniform(0.10, 0.25, size=(num_clusters,))
        self.weights = self.rng.uniform(0.5, 1.5, size=(num_clusters,))
        self.weights /= np.sum(self.weights)

        # Baseline static ecological prior field
        self.static_prior = self._compute_field(self.centers)

    def _compute_field(self, centers: np.ndarray) -> np.ndarray:
        """Compute normalized 2D animal concentration for given centers."""
        rows = np.linspace(0.0, 1.0, self.grid.height)
        cols = np.linspace(0.0, 1.0, self.grid.width)
        grid_x, grid_y = np.meshgrid(cols, rows)

        field = np.zeros((self.grid.height, self.grid.width), dtype=np.float64)
        for i in range(self.num_clusters):
            cx, cy = centers[i]
            dist_sq = (grid_x - cx) ** 2 + (grid_y - cy) ** 2
            field += self.weights[i] * np.exp(-dist_sq / (2.0 * self.spreads[i] ** 2))

        max_val = np.max(field)
        if max_val > 0:
            field /= max_val
        return field.flatten()

    def step(self) -> np.ndarray:
        """Drift clusters slightly and compute normalized 2D animal concentration."""
        # Random walk drift bounded in [0.1, 0.9]
        drift = self.rng.normal(0.0, self.drift_sigma, size=self.centers.shape)
        self.centers = np.clip(self.centers + drift, 0.1, 0.9)
        return self._compute_field(self.centers)


class AttackerPopulation:
    """Manages intruder arrivals, target selection, and physical movement."""

    def __init__(
        self,
        grid: GridSpec,
        arrival_rate: float = 0.25,
        attacker_type: Literal["rational", "suqr"] = "rational",
        suqr_weights: tuple[float, float, float] = (-2.0, 1.5, 0.5),
        rng: np.random.Generator | None = None,
    ) -> None:
        self.grid = grid
        self.arrival_rate = arrival_rate
        self.attacker_type = attacker_type
        self.suqr_weights = suqr_weights
        self.rng = rng if rng is not None else np.random.default_rng(42)

        self.next_poacher_id = 0
        self.active_poachers: list[PoacherAgent] = []
        self.perimeter_cells = self._get_perimeter_cells()

    def _get_perimeter_cells(self) -> list[tuple[int, int]]:
        """Get list of (row, col) coordinates along grid perimeter."""
        h, w = self.grid.height, self.grid.width
        cells: list[tuple[int, int]] = []
        for c in range(w):
            cells.append((0, c))
            cells.append((h - 1, c))
        for r in range(1, h - 1):
            cells.append((r, 0))
            cells.append((r, w - 1))
        return sorted(set(cells))

    def select_target(
        self,
        coverage: np.ndarray,
        animal_values: np.ndarray,
    ) -> tuple[int, int, int]:
        """Select target cell based on rational best-response or SUQR choice model."""
        n = self.grid.num_cells
        # Attacker payoffs: Ra = animal_values, Pa = -1.0
        ra = animal_values
        pa = -1.0

        if self.attacker_type == "rational":
            # Attacker expected utility: x_i * Pa + (1 - x_i) * Ra_i
            u_a = coverage * pa + (1.0 - coverage) * ra
            target_cid = int(np.argmax(u_a))
        elif self.attacker_type == "suqr":
            w1, w2, w3 = self.suqr_weights
            logits = w1 * coverage + w2 * ra + w3 * pa
            logits -= np.max(logits)  # Numerical stability
            probs = np.exp(logits)
            probs /= np.sum(probs)
            target_cid = int(self.rng.choice(n, p=probs))
        else:
            target_cid = int(np.argmax(animal_values))

        t_row = target_cid // self.grid.width
        t_col = target_cid % self.grid.width
        return t_row, t_col, target_cid

    def step(
        self,
        current_step: int,
        coverage: np.ndarray,
        animal_values: np.ndarray,
        realised_patrol: np.ndarray,
    ) -> tuple[list[PoacherAgent], list[PoacherAgent]]:
        """Advance intruder arrivals and movements by one time step.

        Args:
            current_step: Current episode step counter.
            coverage: Defender mixed strategy coverage vector x in [0, 1]^N.
            animal_values: Current wildlife values v in [0, 1]^N.
            realised_patrol: Binary patrol vector A in {0, 1}^N.

        Returns:
            Tuple of (newly_intercepted_poachers, newly_attacked_poachers).
        """
        intercepted: list[PoacherAgent] = []
        attacked: list[PoacherAgent] = []

        # 1. Spawn new poachers via Poisson process
        num_new = int(self.rng.poisson(self.arrival_rate))
        for _ in range(num_new):
            p_idx = int(self.rng.choice(len(self.perimeter_cells)))
            start_r, start_c = self.perimeter_cells[p_idx]
            t_r, t_c, t_cid = self.select_target(coverage, animal_values)

            agent = PoacherAgent(
                id=self.next_poacher_id,
                row=start_r,
                col=start_c,
                target_row=t_r,
                target_col=t_c,
                target_cell_id=t_cid,
                entry_step=current_step,
            )
            self.next_poacher_id += 1
            self.active_poachers.append(agent)

        # 2. Advance active poachers
        surviving_poachers: list[PoacherAgent] = []

        for p in self.active_poachers:
            curr_cid = p.row * self.grid.width + p.col

            # Check for Interception by realised patrol
            if realised_patrol[curr_cid] > 0.5:
                p.status = PoacherStatus.INTERCEPTED
                p.intercepted_step = current_step
                intercepted.append(p)
                continue

            # Check if arrived at target
            if p.row == p.target_row and p.col == p.target_col:
                # Attack executes!
                p.status = PoacherStatus.ATTACKED
                attacked.append(p)
                continue

            # Move one cell toward target (shortest path)
            dr = np.sign(p.target_row - p.row)
            dc = np.sign(p.target_col - p.col)

            # Move along row or col (stochastically or alternate)
            if dr != 0 and dc != 0:
                if self.rng.random() < 0.5:
                    p.row += int(dr)
                else:
                    p.col += int(dc)
            elif dr != 0:
                p.row += int(dr)
            elif dc != 0:
                p.col += int(dc)

            # Re-check interception at new location
            new_cid = p.row * self.grid.width + p.col
            if realised_patrol[new_cid] > 0.5:
                p.status = PoacherStatus.INTERCEPTED
                p.intercepted_step = current_step
                intercepted.append(p)
            else:
                surviving_poachers.append(p)

        self.active_poachers = surviving_poachers
        return intercepted, attacked
