"""B4 Ours: Agentic Security Game (ASG) Full Pipeline.

Integrates:
1. Calibrated detection probabilities.
2. 2D spatial Bayesian belief filter (diffusion, prior relaxation, log-odds updates).
3. Stackelberg security game payoffs (SPEC §7.1).
4. Fast exact ORIGAMI solver (or SUQR bounded-rational solver).
5. Marginal-preserving comb sampler (SPEC §7.5).

Reference: SPEC §6, §7, §9.
"""

from __future__ import annotations

import json
from typing import Literal

import numpy as np

from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
from asg.game.origami import solve_origami
from asg.game.payoffs import build_security_game_payoffs
from asg.game.sampling import sample_comb_patrol
from asg.perception.calibration import load_platt_calibrator
from asg.sim.baselines.base import BasePlanner, SimObservation
from asg.utils.config import get_repo_root


class B4OursPlanner(BasePlanner):
    """B4 Ours: Principled Bayesian Perception + Stackelberg Game Core."""

    def __init__(
        self,
        solver_type: Literal["origami", "suqr"] = "origami",
        use_calibration: bool = True,
        variant_a: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name=f"B4_ours_{solver_type}", rng=rng)
        self.solver_type = solver_type
        self.use_calibration = use_calibration
        self.variant_a = variant_a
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
            flr = float(b_data.get("false_alarm", 0.0267))
        else:
            pi, s, flr = 0.40, 0.3932, 0.0267

        self.bayes_cfg = BayesFilterConfig(
            spatial_diffusion=0.10,
            prior_relaxation=0.05,
            pi=pi,
            sensitivity=s,
            false_alarm=flr,
            tempering=0.50,
            animal_ema=0.90,
        )

    def reset(self) -> None:
        if self.filter is not None:
            self.filter.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = obs.budget

        if self.filter is None or self.filter.grid.num_cells != n:
            self.filter = BayesianBeliefFilter(
                grid=obs.grid,
                config=self.bayes_cfg,
                prior_belief=0.05,
                static_animal_prior=0.10,
            )

        # 1. Calibrate human detections
        calibrated_human_dets: list[tuple[int, float]] = []
        for cid, raw_score in obs.human_detections:
            if self.use_calibration:
                cal_score = float(self.calibrator.predict(raw_score)[0])
            else:
                cal_score = raw_score
            calibrated_human_dets.append((cid, cal_score))

        # 2. Step 2D Spatial Bayesian Belief Filter
        b_threat, v_animal = self.filter.step(
            observed_mask=obs.observed_mask,
            human_detections=calibrated_human_dets,
            animal_detections=obs.animal_detections,
        )

        # 3. Construct Security Game Payoff Matrix (SPEC §7.1)
        # Combine dynamic animal observation with base ecological prior
        eff_animal_value = np.maximum(v_animal, obs.prior)
        payoffs = build_security_game_payoffs(
            animal_values=eff_animal_value,
            threat_beliefs=b_threat,
            c_pen=1.0,
            g_gain=1.0,
            variant_a=self.variant_a,
        )

        # 4. Solve Game Core (ORIGAMI)
        res = solve_origami(payoffs, m=m)
        coverage = res.coverage

        # 5. Marginal-Preserving Patrol Action Realization
        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
