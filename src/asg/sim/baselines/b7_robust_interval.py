"""B7 Robust Interval Planner: Stackelberg patrol planning under perception intervals.

Implements SPEC §7.4:
- Translates Bayesian belief and sensor degradation into valuation credible intervals.
- Solves interval-uncertainty Stackelberg Security Game via robust Multi-LP.
- Guarantees worst-case utility bounds against strategic poachers.
- Reference: Kiekintveld et al., AAMAS 2013.
"""

from __future__ import annotations

import json

import numpy as np

from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
from asg.game.robust_game import build_interval_payoffs, solve_robust_sse_lp
from asg.game.sampling import sample_comb_patrol
from asg.perception.calibration import load_platt_calibrator
from asg.sim.baselines.base import BasePlanner, SimObservation
from asg.utils.config import get_repo_root


class B7RobustIntervalPlanner(BasePlanner):
    """B7: Robust Interval Security Game Planner under Perception Uncertainty."""

    def __init__(
        self,
        uncertainty_half_width: float = 0.15,
        use_calibration: bool = True,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name="B7_robust_interval", rng=rng)
        self.uncertainty_half_width = uncertainty_half_width
        self.use_calibration = use_calibration
        self.filter: BayesianBeliefFilter | None = None

        # Load the same persisted calibrator used by API and dashboard inference.
        root = get_repo_root()
        self.calibrator = load_platt_calibrator(
            root / "data" / "calibration" / "detector_noise_tables.json"
        )

        # Load belief parameters from Phase 4
        belief_file = root / "data" / "calibration" / "belief_params.json"
        if belief_file.exists():
            with open(belief_file, encoding="utf-8") as f:
                b_data = json.load(f)
            pi = float(b_data.get("pi", 0.40))
            s = float(b_data.get("sensitivity", 0.3932))
            fa = float(b_data.get("false_alarm", 0.0267))
            self.bayes_cfg = BayesFilterConfig(
                sensitivity=s,
                false_alarm=fa,
                pi=pi,
                spatial_diffusion=0.10,
                prior_relaxation=0.05,
            )
        else:
            self.bayes_cfg = BayesFilterConfig()

    def reset(self) -> None:
        """Reset internal Bayesian filter."""
        self.filter = None

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        """Compute robust interval coverage and sampled action.

        Args:
            obs: Current simulation step observation.

        Returns:
            Tuple of (robust_coverage, discrete_action).
        """
        n = obs.grid.num_cells
        m = obs.budget

        if self.filter is None or self.filter.grid.num_cells != n:
            self.filter = BayesianBeliefFilter(
                grid=obs.grid,
                config=self.bayes_cfg,
                prior_belief=0.05,
                static_animal_prior=0.10,
            )

        # 1. Calibrate detections
        calibrated_human_dets: list[tuple[int, float]] = []
        for cid, raw_score in obs.human_detections:
            if self.use_calibration:
                cal_score = float(self.calibrator.predict(raw_score)[0])
            else:
                cal_score = raw_score
            calibrated_human_dets.append((cid, cal_score))

        # 2. Bayesian belief filter step
        b_threat, v_animal = self.filter.step(
            observed_mask=obs.observed_mask,
            human_detections=calibrated_human_dets,
            animal_detections=obs.animal_detections,
        )

        eff_animal_value = np.maximum(v_animal, obs.prior)

        # 3. Construct Credible Valuation Interval [v_lo, v_hi]
        delta = self.uncertainty_half_width
        v_lo = np.clip(eff_animal_value - delta, 0.01, 1.0)
        v_hi = np.clip(eff_animal_value + delta, 0.01, 1.0)

        # 4. Build Interval Payoffs
        payoffs = build_interval_payoffs(v_lo=v_lo, v_hi=v_hi, alpha_d=0.5, alpha_a=0.5)

        # 5. Solve Robust Multi-LP
        res = solve_robust_sse_lp(payoffs, m=m)
        coverage = res.coverage

        # 6. Sample discrete patrol action
        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
