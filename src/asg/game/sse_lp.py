"""Exact Strong Stackelberg Equilibrium (SSE) solver via Multiple Linear Programs.

References:
    Conitzer & Sandholm, "Computing the optimal strategy to commit to", EC 2006.
    SPEC.md §7.2:
        For each candidate attacker target j solve LP_j:
            max_x  U^d_j(x) = Pd_j + x_j * (Rd_j - Pd_j)
            s.t.   U^a_j(x) >= U^a_i(x)   for all i
                   sum_i x_i <= m,  0 <= x_i <= 1
        SSE value = max_j value(LP_j) over feasible LPs; return x*, j*.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from asg.game.payoffs import SecurityGamePayoffs


@dataclass(frozen=True)
class SSEResult:
    """Solution to a Strong Stackelberg Security Game.

    Attributes:
        defender_value: Expected utility of the defender U^d(x*, j*).
        attacker_value: Expected utility of the attacker U^a(x*, j*).
        coverage: Patrol coverage probabilities x_i in [0, 1], sum(x) <= m.
        attacked_target: Follower best-response target index j*.
        is_feasible: Whether at least one target LP was feasible.
    """

    defender_value: float
    attacker_value: float
    coverage: np.ndarray
    attacked_target: int
    is_feasible: bool


def solve_sse_lp(
    payoffs: SecurityGamePayoffs,
    m: float,
) -> SSEResult:
    """Solve Strong Stackelberg Equilibrium (SSE) via one LP per candidate attacker target.

    Implements SPEC.md §7.2 using SciPy's HiGHS interior point / simplex solver.

    Args:
        payoffs: SecurityGamePayoffs container containing Rd, Pd, Ra, Pa.
        m: Total available patrol resource units (m >= 1).

    Returns:
        SSEResult with optimal defender coverage and attacked target.
    """
    Rd = np.asarray(payoffs.Rd, dtype=float)
    Pd = np.asarray(payoffs.Pd, dtype=float)
    Ra = np.asarray(payoffs.Ra, dtype=float)
    Pa = np.asarray(payoffs.Pa, dtype=float)
    n = payoffs.num_targets

    # d_i = Pa_i - Ra_i: slope of attacker utility with respect to coverage x_i
    # Note d_i < 0 since Pa_i < Ra_i
    d = Pa - Ra

    best_val = -np.inf
    best_coverage: np.ndarray | None = None
    best_target = -1
    best_att_val = -np.inf

    bounds = [(0.0, 1.0)] * n

    for j in range(n):
        # LP_j Objective: maximize U^d_j(x) = Pd_j + x_j * (Rd_j - Pd_j)
        # Minimize c^T x where c_j = -(Rd_j - Pd_j), c_i = 0 for i != j
        c = np.zeros(n, dtype=float)
        c[j] = -(Rd[j] - Pd[j])

        # Incentive constraints: U^a_j(x) >= U^a_i(x) for all i
        # Ra_j + d_j * x_j >= Ra_i + d_i * x_i
        # d_i * x_i - d_j * x_j <= Ra_j - Ra_i
        A = np.zeros((n, n), dtype=float)
        b = np.zeros(n, dtype=float)

        for i in range(n):
            A[i, i] += d[i]
            A[i, j] -= d[j]
            b[i] = Ra[j] - Ra[i]

        # Resource budget constraint: sum_i x_i <= m
        # Stack into fixed (n + 1, n) constraint system
        A_full = np.zeros((n + 1, n), dtype=float)
        b_full = np.zeros(n + 1, dtype=float)
        A_full[:n, :] = A
        A_full[n, :] = 1.0
        b_full[:n] = b
        b_full[n] = float(m)

        # Solve LP using HiGHS
        res = linprog(c, A_ub=A_full, b_ub=b_full, bounds=bounds, method="highs")

        if res.status == 0:
            x_j = res.x
            # Actual defender expected utility for target j
            def_val = float(Pd[j] - res.fun)

            # Compute attacker expected utility on target j
            att_val = float(Ra[j] + d[j] * x_j[j])

            # Strong Stackelberg tie-breaking: prefer higher defender value
            if def_val > best_val:
                best_val = def_val
                best_coverage = x_j.copy()
                best_target = j
                best_att_val = att_val

    if best_coverage is None:
        # Fallback to uniform coverage if all LPs fail (e.g. ill-conditioned constraints)
        uniform_cov = np.full(n, min(1.0, float(m) / n), dtype=float)
        return SSEResult(
            defender_value=-np.inf,
            attacker_value=np.inf,
            coverage=uniform_cov,
            attacked_target=-1,
            is_feasible=False,
        )

    # Ensure numerical precision bounds
    best_coverage = np.clip(best_coverage, 0.0, 1.0)
    total_cov = float(np.sum(best_coverage))
    if total_cov > m:
        best_coverage = best_coverage * (m / total_cov)

    return SSEResult(
        defender_value=best_val,
        attacker_value=best_att_val,
        coverage=best_coverage,
        attacked_target=best_target,
        is_feasible=True,
    )
