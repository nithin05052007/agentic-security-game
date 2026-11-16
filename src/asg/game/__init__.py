"""Game-theoretic patrol solvers: SSE, ORIGAMI, and SUQR."""

from asg.game.origami import solve_origami
from asg.game.path_planning import (
    RecedingHorizonPathController,
    TimeExpandedTourPlanner,
    UAVKinematicsConfig,
    is_path_feasible,
    min_energy_to_depot,
    step_energy_cost,
)
from asg.game.payoffs import SecurityGamePayoffs, build_security_game_payoffs
from asg.game.robust_game import (
    IntervalPayoffs,
    RobustSSEResult,
    build_interval_payoffs,
    solve_robust_sse_lp,
)
from asg.game.sampling import sample_comb_patrol, sample_patrol_comb, verify_marginal_preservation
from asg.game.sse_lp import SSEResult, solve_sse_lp
from asg.game.suqr import SUQRResult, solve_suqr

__all__ = [
    "SecurityGamePayoffs",
    "build_security_game_payoffs",
    "SSEResult",
    "solve_sse_lp",
    "solve_origami",
    "SUQRResult",
    "solve_suqr",
    "sample_patrol_comb",
    "sample_comb_patrol",
    "verify_marginal_preservation",
    "UAVKinematicsConfig",
    "is_path_feasible",
    "step_energy_cost",
    "min_energy_to_depot",
    "RecedingHorizonPathController",
    "TimeExpandedTourPlanner",
    "IntervalPayoffs",
    "build_interval_payoffs",
    "RobustSSEResult",
    "solve_robust_sse_lp",
]
