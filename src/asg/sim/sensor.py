"""Empirical noise-conditioned sensor emulation for closed-loop simulation.

Emulates aerial thermal detector behavior directly from empirical noise tables
(data/calibration/detector_noise_tables.json) derived from real BIRDSAI thermal
evaluations in Phase 2.

Reference: SPEC §5, SPEC §8.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from asg.utils.config import get_repo_root


class SensorModel:
    """Noise-conditioned sensor detector emulator.

    Simulates true positive detections and false positive alarms across grid cells
    conditioned on thermal sensor noise level sigma.

    Attributes:
        noise_sigma: Environmental/sensor noise standard deviation sigma in [0.0, 0.5].
        noise_table: Empirical parameter dictionary loaded from calibration table.
    """

    def __init__(
        self,
        noise_sigma: float = 0.0,
        table_path: Path | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize sensor model.

        Args:
            noise_sigma: Noise level sigma (closest level in table is chosen).
            table_path: Path to detector noise JSON table.
            rng: NumPy random generator for reproducible stochastic sampling.
        """
        self.noise_sigma = float(noise_sigma)
        if rng is not None:
            seed_val = int(rng.integers(0, 2**62))
            seq = np.random.SeedSequence(seed_val)
            s_human, s_animal = seq.spawn(2)
            self.human_rng = np.random.default_rng(s_human)
            self.animal_rng = np.random.default_rng(s_animal)
        else:
            self.human_rng = np.random.default_rng(42)
            self.animal_rng = np.random.default_rng(43)
        self.rng = self.human_rng

        if table_path is None:
            root = get_repo_root()
            table_path = root / "data" / "calibration" / "detector_noise_tables.json"

        if not table_path.exists():
            raise FileNotFoundError(f"Detector noise tables not found at {table_path}")

        with open(table_path, encoding="utf-8") as f:
            full_table: dict[str, Any] = json.load(f)

        self.noise_levels = full_table["noise_levels"]
        self.params = self._get_params_for_sigma(self.noise_sigma)

    def _get_params_for_sigma(self, sigma: float) -> dict[str, float]:
        """Piecewise linear interpolation across empirical calibration levels."""
        keys = sorted(self.noise_levels.keys(), key=lambda k: float(k.replace("sigma_", "")))
        sigmas = [float(k.replace("sigma_", "")) for k in keys]

        if sigma <= sigmas[0]:
            return {k: float(v) for k, v in self.noise_levels[keys[0]].items()}
        if sigma >= sigmas[-1]:
            return {k: float(v) for k, v in self.noise_levels[keys[-1]].items()}

        # Find enclosing interval [s_lo, s_hi]
        for i in range(len(sigmas) - 1):
            s_lo, s_hi = sigmas[i], sigmas[i + 1]
            if s_lo <= sigma <= s_hi:
                alpha = (sigma - s_lo) / (s_hi - s_lo) if (s_hi - s_lo) > 1e-9 else 0.0
                lo_dict = self.noise_levels[keys[i]]
                hi_dict = self.noise_levels[keys[i + 1]]
                interpolated: dict[str, float] = {}
                for param_k in lo_dict:
                    val_lo = float(lo_dict[param_k])
                    val_hi = float(hi_dict[param_k])
                    interpolated[param_k] = (1.0 - alpha) * val_lo + alpha * val_hi
                return interpolated

        return {k: float(v) for k, v in self.noise_levels[keys[-1]].items()}

    def set_noise_level(self, sigma: float) -> None:
        """Dynamically update sensor noise level."""
        self.noise_sigma = float(sigma)
        self.params = self._get_params_for_sigma(self.noise_sigma)

    def observe(
        self,
        observed_mask: np.ndarray,
        poacher_cells: list[int],
        animal_cells: list[int],
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """Generate empirical detections for cells inside sensor footprint.

        Args:
            observed_mask: Boolean array of shape (num_cells,) indicating observed cells.
            poacher_cells: List of cell IDs containing true poacher threats.
            animal_cells: List of cell IDs containing true animals.

        Returns:
            Tuple of (human_detections, animal_detections), where each detection
            is a (cell_id, raw_confidence) tuple.
        """
        human_detections: list[tuple[int, float]] = []
        animal_detections: list[tuple[int, float]] = []

        poacher_set = set(poacher_cells)
        animal_set = set(animal_cells)

        sensitivity = self.params["sensitivity"]
        fp_rate = self.params["fp_rate_per_cell"]
        tp_mean = self.params["tp_score_mean"]
        tp_std = max(1e-4, self.params["tp_score_std"])
        fp_mean = self.params["fp_score_mean"]
        fp_std = max(1e-4, self.params["fp_score_std"])

        num_cells = len(observed_mask)

        for cid in range(num_cells):
            if not observed_mask[cid]:
                continue  # Outside sensor footprint

            # Check for True Poacher Presence
            if cid in poacher_set:
                # Stochastic detection according to empirical sensitivity
                if self.rng.random() < sensitivity:
                    score = float(self.rng.normal(tp_mean, tp_std))
                    score = float(np.clip(score, 0.15, 0.99))
                    human_detections.append((cid, score))
            else:
                # Empty cell: evaluate false positive generation
                if self.rng.random() < fp_rate:
                    score = float(self.rng.normal(fp_mean, fp_std))
                    score = float(np.clip(score, 0.15, 0.99))
                    human_detections.append((cid, score))

            # Animal observation (independent CRN stream to maintain noise invariance)
            if cid in animal_set:
                if self.animal_rng.random() < 0.70:  # Nominal thermal animal detectability
                    score = float(self.animal_rng.normal(0.60, 0.15))
                    score = float(np.clip(score, 0.15, 0.99))
                    animal_detections.append((cid, score))

        return human_detections, animal_detections
