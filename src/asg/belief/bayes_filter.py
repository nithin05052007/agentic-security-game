"""Principled Bayesian spatial belief filter for aerial anti-poaching surveillance.

Implements the 2D spatial Bayesian belief filter specified in SPEC §6:
1. Spatial diffusion (parameter lambda) modeling poacher dispersion into adjacent cells.
2. Prior relaxation (parameter kappa) pulling unobserved regions toward background baseline.
3. Calibrated log-odds likelihood update incorporating true-positive prevalence (pi),
   sensor sensitivity (s), false-alarm rate (f), and tempering factor (tau).
4. Exponential Moving Average (EMA) tracking of wildlife concentrations (animal valuation).

Legacy exponential decay is recovered as an exact special case when lambda = 0
and no observations occur.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import expit, logit

from asg.belief.grid_mapping import GridSpec


@dataclass
class BayesFilterConfig:
    """Configuration parameters for BayesianBeliefFilter.

    Attributes:
        spatial_diffusion: Diffusion fraction lambda in [0, 1).
        prior_relaxation: Relaxation fraction kappa in [0, 1].
        pi: Pre-test true positive prevalence in emitted boxes in (0, 1).
        sensitivity: Sensor true positive rate s = P(detect | target present) in (0, 1).
        false_alarm: Sensor false alarm rate f = P(detect | target absent) in (0, 1).
        tempering: Observation tempering exponent tau in (0, 1].
        animal_ema: Smoothing factor alpha for animal valuation in [0, 1].
        clip_eps: Numerical clipping bound for probabilities (default 1e-4).
        connectivity: Spatial neighbor connectivity (4 or 8).
    """

    spatial_diffusion: float = 0.10
    prior_relaxation: float = 0.05
    pi: float = 0.40
    sensitivity: float = 0.50
    false_alarm: float = 0.05
    tempering: float = 0.50
    animal_ema: float = 0.90
    clip_eps: float = 1e-4
    connectivity: Literal[4, 8] = 4

    def __post_init__(self) -> None:
        if not (0.0 <= self.spatial_diffusion < 1.0):
            raise ValueError(f"spatial_diffusion must be in [0, 1), got {self.spatial_diffusion}")
        if not (0.0 <= self.prior_relaxation <= 1.0):
            raise ValueError(f"prior_relaxation must be in [0, 1], got {self.prior_relaxation}")
        if not (0.0 < self.pi < 1.0):
            raise ValueError(f"pi must be in (0, 1), got {self.pi}")
        if not (0.0 < self.sensitivity < 1.0):
            raise ValueError(f"sensitivity must be in (0, 1), got {self.sensitivity}")
        if not (0.0 < self.false_alarm < 1.0):
            raise ValueError(f"false_alarm must be in (0, 1), got {self.false_alarm}")
        if not (0.0 < self.tempering <= 1.0):
            raise ValueError(f"tempering must be in (0, 1], got {self.tempering}")
        if not (0.0 <= self.animal_ema <= 1.0):
            raise ValueError(f"animal_ema must be in [0, 1], got {self.animal_ema}")
        if not (0.0 <= self.clip_eps < 0.1):
            raise ValueError(f"clip_eps must be non-negative and small, got {self.clip_eps}")


class BayesianBeliefFilter:
    """2D Spatial Bayesian belief filter for threat tracking and animal valuation.

    Reference: SPEC §6.

    Attributes:
        grid: Grid specification.
        cfg: Filter hyperparameters.
        b0: Baseline spatial prior array of shape (num_cells,).
        belief: Current threat belief state array of shape (num_cells,).
        animal_value: Current smoothed animal valuation array of shape (num_cells,).
    """

    def __init__(
        self,
        grid: GridSpec,
        config: BayesFilterConfig | None = None,
        prior_belief: float | np.ndarray = 0.05,
        static_animal_prior: float | np.ndarray = 0.10,
    ) -> None:
        """Initialize Bayesian belief filter.

        Args:
            grid: Grid specification defining H and W.
            config: Hyperparameters (uses default if None).
            prior_belief: Threat prior b_0 (scalar or array of shape (N,)).
            static_animal_prior: Baseline animal prior v_0 (scalar or array of shape (N,)).
        """
        self.grid = grid
        self.cfg = config if config is not None else BayesFilterConfig()

        self.b0: np.ndarray
        if isinstance(prior_belief, (int, float)):
            self.b0 = np.full(grid.num_cells, float(prior_belief), dtype=np.float64)
        else:
            self.b0 = np.array(prior_belief, dtype=np.float64)
            if self.b0.shape != (grid.num_cells,):
                raise ValueError(
                    f"prior_belief shape {self.b0.shape} must match ({grid.num_cells},)"
                )

        self.b0 = np.clip(self.b0, self.cfg.clip_eps, 1.0 - self.cfg.clip_eps)
        self.belief: np.ndarray = self.b0.copy()

        # Animal valuation prior v0
        self.v0: np.ndarray
        if isinstance(static_animal_prior, (int, float)):
            self.v0 = np.full(grid.num_cells, float(static_animal_prior), dtype=np.float64)
        else:
            self.v0 = np.array(static_animal_prior, dtype=np.float64)
            if self.v0.shape != (grid.num_cells,):
                raise ValueError(
                    f"static_animal_prior shape {self.v0.shape} must match ({grid.num_cells},)"
                )

        self.animal_value: np.ndarray = self.v0.copy()

        # Precompute neighbor adjacency indices
        self._neighbor_indices = self._precompute_neighbors()

    def _precompute_neighbors(self) -> list[list[int]]:
        """Precompute list of neighbor cell IDs for every cell."""
        h, w = self.grid.height, self.grid.width
        neighbors: list[list[int]] = []

        if self.cfg.connectivity == 4:
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        elif self.cfg.connectivity == 8:
            offsets = [
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ]
        else:
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        for r in range(h):
            for c in range(w):
                cell_nbrs: list[int] = []
                for dr, dc in offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        cell_nbrs.append(nr * w + nc)
                neighbors.append(cell_nbrs)

        return neighbors

    def reset(self) -> None:
        """Reset belief and animal valuations to baseline priors."""
        self.belief = self.b0.copy()
        self.animal_value = self.v0.copy()

    def predict(self) -> np.ndarray:
        """Execute spatial diffusion and prior relaxation (SPEC §6).

        bbar_i = (1 - kappa) * [ (1 - lambda) * b_i(t-1) + lambda * mean_{j in N(i)} b_j(t-1) ]
                 + kappa * b0_i

        Returns:
            Predicted belief array bbar of shape (num_cells,).
        """
        b_prev = self.belief
        b_diffused = np.empty_like(b_prev)

        if self.cfg.spatial_diffusion == 0.0:
            b_diffused = b_prev
        else:
            for i, nbrs in enumerate(self._neighbor_indices):
                if len(nbrs) > 0:
                    nbr_mean = float(np.mean(b_prev[nbrs]))
                    b_diffused[i] = (1.0 - self.cfg.spatial_diffusion) * b_prev[
                        i
                    ] + self.cfg.spatial_diffusion * nbr_mean
                else:
                    b_diffused[i] = b_prev[i]

        # Prior relaxation
        b_bar = (1.0 - self.cfg.prior_relaxation) * b_diffused + self.cfg.prior_relaxation * self.b0
        if self.cfg.clip_eps > 0.0:
            self.belief = np.asarray(
                np.clip(b_bar, self.cfg.clip_eps, 1.0 - self.cfg.clip_eps), dtype=np.float64
            )
        else:
            self.belief = np.asarray(b_bar.copy(), dtype=np.float64)
        return self.belief.copy()

    def update(
        self,
        observed_mask: np.ndarray,
        human_detections: list[tuple[int, float]] | None = None,
        animal_detections: list[tuple[int, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute log-odds likelihood update on observed cells (SPEC §6).

        Unobserved cells retain predicted belief.
        Observed cells receive positive detection likelihood ratios or negative evidence.

        Args:
            observed_mask: Boolean array of shape (num_cells,) indicating UAV FoV.
            human_detections: List of (cell_id, calibrated_prob) for detected humans.
            animal_detections: List of (cell_id, calibrated_prob) for detected animals.

        Returns:
            Tuple of (updated_belief, updated_animal_value).
        """
        if observed_mask.shape != (self.grid.num_cells,):
            raise ValueError(
                f"observed_mask shape {observed_mask.shape} must match ({self.grid.num_cells},)"
            )

        # Bucket human detections by cell
        cell_human_probs: dict[int, list[float]] = {i: [] for i in range(self.grid.num_cells)}
        if human_detections is not None:
            for cid, prob in human_detections:
                if 0 <= cid < self.grid.num_cells:
                    # Clip prob strictly into (0, 1)
                    p_clipped = float(np.clip(prob, self.cfg.clip_eps, 1.0 - self.cfg.clip_eps))
                    cell_human_probs[cid].append(p_clipped)

        # Precompute constants
        logit_pi = float(logit(self.cfg.pi))
        # Negative evidence log-likelihood ratio: log((1 - s) / (1 - f))
        neg_evidence_llr = float(
            np.log((1.0 - self.cfg.sensitivity) / (1.0 - self.cfg.false_alarm))
        )

        # Update observed cells in log-odds space
        for i in range(self.grid.num_cells):
            if not observed_mask[i]:
                continue  # Unobserved cell: retains predict step result

            b_i = self.belief[i]
            l_i = float(logit(b_i))

            probs = cell_human_probs[i]
            if len(probs) > 0:
                # Positive detections: sum tempered log likelihood ratios
                for p_k in probs:
                    log_lr_k = float(logit(p_k)) - logit_pi
                    l_i += self.cfg.tempering * log_lr_k
            else:
                # No detection in observed cell: apply negative evidence
                l_i += neg_evidence_llr

            # Convert back from log-odds to probability
            self.belief[i] = float(expit(l_i))

        # Final numerical safety clipping
        self.belief = np.asarray(
            np.clip(self.belief, self.cfg.clip_eps, 1.0 - self.cfg.clip_eps), dtype=np.float64
        )

        # Update animal valuation EMA
        if animal_detections is not None:
            animal_mass = np.zeros(self.grid.num_cells, dtype=np.float64)
            for cid, prob in animal_detections:
                if 0 <= cid < self.grid.num_cells:
                    animal_mass[cid] += prob

            # Normalize animal mass if any detected
            max_mass = float(np.max(animal_mass))
            if max_mass > 0.0:
                animal_mass /= max_mass

            self.animal_value = np.asarray(
                self.cfg.animal_ema * self.animal_value + (1.0 - self.cfg.animal_ema) * animal_mass,
                dtype=np.float64,
            )

        return self.belief.copy(), self.animal_value.copy()

    def step(
        self,
        observed_mask: np.ndarray,
        human_detections: list[tuple[int, float]] | None = None,
        animal_detections: list[tuple[int, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run predict step followed by update step.

        Args:
            observed_mask: Boolean array indicating observed cells.
            human_detections: Detections of poachers/humans.
            animal_detections: Detections of animals.

        Returns:
            Tuple of (updated_belief, updated_animal_value).
        """
        self.predict()
        return self.update(
            observed_mask=observed_mask,
            human_detections=human_detections,
            animal_detections=animal_detections,
        )
