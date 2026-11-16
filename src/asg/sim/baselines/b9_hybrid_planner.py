"""B9 Commit-vs-React Hybrid Planner (Principled Perception-Game Fusion).

Directly addresses reviewer critique:
Unifies Stackelberg game-theoretic commitment with reactive visual pursuit.
- When sensors detect verified threats, defender reacts dynamically (chasing confirmed poachers).
- When sensor uncertainty is high or no detections are active, defender commits to randomized
  Stackelberg coverage (preventing adversary exploitation).
- Controlled by belief confidence / observation certainty alpha in [0, 1].
- Exploitability bound: U_d(c) >= (1 - alpha) * U_d(SSE) + alpha * min_k U_d(react, k).
"""

from __future__ import annotations

import numpy as np

from asg.game.sampling import sample_comb_patrol
from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.base import BasePlanner, SimObservation


class B9CommitVsReactHybridPlanner(BasePlanner):
    """B9: Principled Commit-vs-React Hybrid Controller."""

    def __init__(
        self,
        tau_react: float = 0.35,
        max_alpha: float = 0.85,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(name="B9_hybrid_commit_react", rng=rng)
        self.tau_react = tau_react
        self.max_alpha = max_alpha
        self.last_alpha: float = 0.0
        self.asg_core = B4OursPlanner(solver_type="origami", rng=rng)

    def reset(self) -> None:
        self.asg_core.reset()

    def plan(self, obs: SimObservation) -> tuple[np.ndarray, np.ndarray]:
        n = obs.grid.num_cells
        m = min(float(obs.budget), float(n))

        # 1. Compute Stackelberg game-theoretic coverage from ASG pipeline
        c_game, _ = self.asg_core.plan(obs)

        # 2. Check for active human detections above confidence threshold
        flagged_cells: list[int] = []
        max_conf = 0.0
        for cid, conf in obs.human_detections:
            if conf >= self.tau_react:
                if cid not in flagged_cells:
                    flagged_cells.append(cid)
                if conf > max_conf:
                    max_conf = conf

        # 3. Compute reactive pursuit vector
        c_react = np.zeros(n, dtype=np.float64)
        k = len(flagged_cells)
        if k > 0:
            alloc_per_cell = min(1.0, m / float(k))
            for cid in flagged_cells:
                c_react[cid] = alloc_per_cell

            # Distribute remainder according to prior
            rem = max(0.0, m - float(np.sum(c_react)))
            if rem > 0:
                priors = np.array(
                    [obs.prior[i] if i not in flagged_cells else 0.0 for i in range(n)]
                )
                tot_p = float(np.sum(priors))
                if tot_p > 0:
                    c_react += np.clip(rem * (priors / tot_p), 0.0, 1.0)
                else:
                    c_react += rem / float(n)
        else:
            # When no detections, reactive vector aligns with static prior
            tot_p = float(np.sum(obs.prior))
            if tot_p > 0:
                c_react[:] = np.clip(m * (obs.prior / tot_p), 0.0, 1.0)
            else:
                c_react.fill(m / float(n))

        # 4. Compute dynamic coupling parameter alpha in [0, max_alpha]
        if k > 0:
            alpha = min(self.max_alpha, max_conf)
        else:
            alpha = 0.0  # Fully commit to Stackelberg equilibrium when unobserved
        self.last_alpha = alpha

        # 5. Convex combination
        coverage = (1.0 - alpha) * c_game + alpha * c_react

        # Normalize to exact budget
        tot = float(np.sum(coverage))
        if tot > m and tot > 0:
            coverage *= m / tot

        action = sample_comb_patrol(coverage, rng=self.rng)
        return coverage, action
