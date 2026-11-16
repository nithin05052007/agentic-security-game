"""Robust Interval Stackelberg Security Game Solver.

Implements SPEC §7.4:
- Interval payoff uncertainty sets: R_i in [R_lo_i, R_hi_i], C_i in [C_lo_i, C_hi_i].
- Worst-case defender utility maximization under adversarial payoff realization.
- Reference: Kiekintveld et al., 'Security games with interval uncertainty', AAMAS 2013.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class IntervalPayoffs:
    """Interval payoff bounds for defender and attacker across N targets.

    All arrays are 1D float64 of shape (N,).
    """

    r_def_lo: np.ndarray  # Lower bound defender reward R_d
    r_def_hi: np.ndarray  # Upper bound defender reward R_d
    c_def_lo: np.ndarray  # Lower bound defender penalty C_d
    c_def_hi: np.ndarray  # Upper bound defender penalty C_d
    r_att_lo: np.ndarray  # Lower bound attacker reward R_a
    r_att_hi: np.ndarray  # Upper bound attacker reward R_a
    c_att_lo: np.ndarray  # Lower bound attacker penalty C_a
    c_att_hi: np.ndarray  # Upper bound attacker penalty C_a
    num_targets: int


def build_interval_payoffs(
    v_lo: np.ndarray,
    v_hi: np.ndarray,
    alpha_d: float = 0.5,
    alpha_a: float = 0.5,
) -> IntervalPayoffs:
    """Construct interval payoff bounds from lower and upper animal valuation bounds.

    Following SPEC §7.1 and §7.4:
        R_i^d in [alpha_d * v_lo_i, alpha_d * v_hi_i]
        C_i^d in [-v_hi_i, -v_lo_i]
        R_i^a in [v_lo_i, v_hi_i]
        C_i^a in [-alpha_a * v_hi_i, -alpha_a * v_lo_i]

    Args:
        v_lo: Lower bound on animal value (N,).
        v_hi: Upper bound on animal value (N,).
        alpha_d: Interdiction reward multiplier.
        alpha_a: Attacker capture penalty multiplier.

    Returns:
        IntervalPayoffs container.
    """
    v_lo_arr = np.asarray(v_lo, dtype=np.float64)
    v_hi_arr = np.asarray(v_hi, dtype=np.float64)

    if v_lo_arr.shape != v_hi_arr.shape:
        raise ValueError(f"Shape mismatch: v_lo {v_lo_arr.shape} vs v_hi {v_hi_arr.shape}")

    n = v_lo_arr.shape[0]

    r_def_lo = alpha_d * v_lo_arr
    r_def_hi = alpha_d * v_hi_arr

    c_def_lo = -v_hi_arr
    c_def_hi = -v_lo_arr

    r_att_lo = v_lo_arr.copy()
    r_att_hi = v_hi_arr.copy()

    c_att_lo = -alpha_a * v_hi_arr
    c_att_hi = -alpha_a * v_lo_arr

    return IntervalPayoffs(
        r_def_lo=r_def_lo,
        r_def_hi=r_def_hi,
        c_def_lo=c_def_lo,
        c_def_hi=c_def_hi,
        r_att_lo=r_att_lo,
        r_att_hi=r_att_hi,
        c_att_lo=c_att_lo,
        c_att_hi=c_att_hi,
        num_targets=n,
    )


@dataclass(frozen=True)
class RobustSSEResult:
    """Solution of a robust interval Stackelberg security game."""

    coverage: np.ndarray  # Marginal coverage vector c in [0, 1]^N
    worst_case_utility: float  # Guaranteed worst-case defender expected utility
    target_utilities: np.ndarray  # Worst-case defender utility for each target
    attacked_target: int  # Expected target chosen by adversary
    status: str  # Optimization status ("optimal" or failure message)


def solve_robust_sse_lp(payoffs: IntervalPayoffs, m: float) -> RobustSSEResult:
    """Solve the robust worst-case Stackelberg equilibrium using Multi-LP with HiGHS.

    For each candidate attacked target k in {0, ..., N-1}:
        Maximize worst-case defender utility on target k:
            U_d^worst(k, c_k) = c_k * r_def_lo[k] + (1 - c_k) * c_def_lo[k]

        Subject to worst-case attacker best-response incentives:
            For all i != k:
                c_k * c_att_hi[k] + (1 - c_k) * r_att_hi[k] >= c_i * c_att_lo[i] + (1 - c_i) * r_att_lo[i]
            sum(c) <= m
            0 <= c_i <= 1 for all i

    Args:
        payoffs: IntervalPayoffs container.
        m: Total defender patrol resource budget.

    Returns:
        RobustSSEResult containing optimal coverage and worst-case utility.
    """
    n = payoffs.num_targets
    budget = min(float(m), float(n))

    best_obj = -float("inf")
    best_c = np.full(n, budget / n, dtype=np.float64)
    best_target = 0
    all_target_utils = np.full(n, -float("inf"), dtype=np.float64)

    # Solve an LP for each possible attacked target k
    for k in range(n):
        # Objective: Maximize c_k * r_def_lo[k] + (1 - c_k) * c_def_lo[k]
        # In linprog (minimization): minimize - (r_def_lo[k] - c_def_lo[k]) * c_k
        c_coeff = np.zeros(n, dtype=np.float64)
        c_coeff[k] = -(payoffs.r_def_lo[k] - payoffs.c_def_lo[k])

        # Inequality constraints: A_ub @ c <= b_ub
        # 1. Budget constraint: sum(c) <= m
        # 2. Incentive compatibility: for each i != k:
        #    c_k * (c_att_hi[k] - r_att_hi[k]) + r_att_hi[k] >= c_i * (c_att_lo[i] - r_att_lo[i]) + r_att_lo[i]
        #    => c_i * (c_att_lo[i] - r_att_lo[i]) - c_k * (c_att_hi[k] - r_att_hi[k]) <= r_att_hi[k] - r_att_lo[i]

        num_ineq = 1 + (n - 1)
        a_ub = np.zeros((num_ineq, n), dtype=np.float64)
        b_ub = np.zeros(num_ineq, dtype=np.float64)

        # Constraint 0: sum(c) <= m
        a_ub[0, :] = 1.0
        b_ub[0] = budget

        # Constraints 1..N-1: IC for i != k
        row_idx = 1
        for i in range(n):
            if i == k:
                continue
            # Coefficient on c_i
            a_ub[row_idx, i] = payoffs.c_att_lo[i] - payoffs.r_att_lo[i]
            # Coefficient on c_k
            a_ub[row_idx, k] = -(payoffs.c_att_hi[k] - payoffs.r_att_hi[k])
            # RHS: r_att_hi[k] - r_att_lo[i]
            b_ub[row_idx] = payoffs.r_att_hi[k] - payoffs.r_att_lo[i]
            row_idx += 1

        bounds = [(0.0, 1.0) for _ in range(n)]

        res = linprog(
            c=c_coeff,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
        )

        if res.success:
            cand_c = np.clip(res.x, 0.0, 1.0)
            u_worst = float(
                cand_c[k] * payoffs.r_def_lo[k] + (1.0 - cand_c[k]) * payoffs.c_def_lo[k]
            )
            all_target_utils[k] = u_worst
            if u_worst > best_obj:
                best_obj = u_worst
                best_c = cand_c
                best_target = k

    # Fallback to uniform on failure
    if best_obj == -float("inf"):
        uniform_cov = np.full(n, budget / n, dtype=np.float64)
        worst_u = float(
            np.mean(uniform_cov * payoffs.r_def_lo + (1.0 - uniform_cov) * payoffs.c_def_lo)
        )
        return RobustSSEResult(
            coverage=uniform_cov,
            worst_case_utility=worst_u,
            target_utilities=all_target_utils,
            attacked_target=0,
            status="fallback_uniform",
        )

    return RobustSSEResult(
        coverage=best_c,
        worst_case_utility=best_obj,
        target_utilities=all_target_utils,
        attacked_target=best_target,
        status="optimal",
    )
