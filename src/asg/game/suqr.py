"""Bounded-rational Subjective Utility Quantal Response (SUQR) patrol solver.

References:
    Nguyen, Yang, Azaria, Kraus, Tambe, "Analyzing the Effectiveness of SUQR
    in Security Games", AAAI 2013.
    SPEC.md §7.3:
        q_i(x) = exp(w1*x_i + w2*Ra_i + w3*Pa_i + w4*psi_i) / sum_j exp(...)
        psi_i = log(b_i + 1e-3)
        Defender maximises sum_i q_i(x) * U^d_i(x) subject to sum x_i <= m, 0 <= x_i <= 1.
"""

from dataclasses import dataclass

import numpy as np
import torch

from asg.game.payoffs import SecurityGamePayoffs


@dataclass(frozen=True)
class SUQRResult:
    """Solution to an SUQR game optimization.

    Attributes:
        defender_value: Expected defender utility under bounded-rational attacker.
        coverage: Optimal patrol coverage vector x_i in [0, 1], sum x_i <= m.
        attack_probabilities: Softmax attack probability distribution q_i.
        restart_values: Defender utilities achieved across all random restarts.
        restart_std: Standard deviation of utilities across restarts (non-convexity metric).
    """

    defender_value: float
    coverage: np.ndarray
    attack_probabilities: np.ndarray
    restart_values: list[float]
    restart_std: float


def project_to_capped_simplex(y: np.ndarray, m: float) -> np.ndarray:
    """Compute exact Euclidean projection onto capped simplex {x in [0, 1]^N | sum x_i <= m}.

    Solves min_x 0.5 * ||x - y||^2 s.t. 0 <= x_i <= 1, sum x_i <= m.
    The solution has the form x_i = clip(y_i - lambda, 0, 1) where lambda >= 0 is
    determined via bisection.

    Args:
        y: Unconstrained point in R^N.
        m: Budget upper bound.

    Returns:
        Feasible projection x in [0, 1]^N with sum(x) <= m.
    """
    clipped_zero = np.clip(y, 0.0, 1.0)
    if float(np.sum(clipped_zero)) <= m + 1e-9:
        return clipped_zero

    # Binary search for dual variable lambda > 0
    lo = float(np.min(y) - 1.0)
    hi = float(np.max(y))

    for _ in range(50):
        mid = (lo + hi) / 2.0
        val = float(np.sum(np.clip(y - mid, 0.0, 1.0)))
        if val > m:
            lo = mid
        else:
            hi = mid

    return np.clip(y - hi, 0.0, 1.0)


def solve_suqr(
    payoffs: SecurityGamePayoffs,
    threat_beliefs: np.ndarray,
    m: float,
    weights: dict[str, float] | None = None,
    num_restarts: int = 20,
    num_iterations: int = 80,
    lr: float = 0.05,
    seed: int = 42,
) -> SUQRResult:
    """Solve defender coverage against a bounded-rational SUQR adversary.

    Uses projected gradient ascent with PyTorch autograd and multiple restarts.

    Args:
        payoffs: SecurityGamePayoffs container.
        threat_beliefs: Prior poacher belief vector b_i in [0, 1].
        m: Patrol resources constraint (sum x_i <= m).
        weights: Dictionary of SUQR weights {'w1': float, 'w2': float, 'w3': float, 'w4': float}.
                 Expected signs: w1 < 0, w2 > 0, w3 > 0, w4 >= 0.
        num_restarts: Number of random restarts K (default: >= 20).
        num_iterations: Gradient ascent steps per restart.
        lr: Learning rate for gradient ascent.
        seed: Random seed for deterministic reproducibility.

    Returns:
        SUQRResult with optimal coverage, attack probabilities, and restart diagnostics.
    """
    if weights is None:
        # Default literature-consistent signs per SPEC §7.3
        weights = {"w1": -2.0, "w2": 1.0, "w3": 1.0, "w4": 1.0}

    w1 = float(weights.get("w1", -2.0))
    w2 = float(weights.get("w2", 1.0))
    w3 = float(weights.get("w3", 1.0))
    w4 = float(weights.get("w4", 1.0))

    n = payoffs.num_targets
    Rd = torch.tensor(payoffs.Rd, dtype=torch.float32)
    Pd = torch.tensor(payoffs.Pd, dtype=torch.float32)
    Ra = torch.tensor(payoffs.Ra, dtype=torch.float32)
    Pa = torch.tensor(payoffs.Pa, dtype=torch.float32)

    b = np.asarray(threat_beliefs, dtype=float)
    psi = torch.tensor(np.log(b + 1e-3), dtype=torch.float32)

    rng = np.random.default_rng(seed)

    best_val = -np.inf
    best_x = np.zeros(n, dtype=float)
    best_q = np.zeros(n, dtype=float)
    restart_values: list[float] = []

    # Constant term in attacker exponent: w2*Ra + w3*Pa + w4*psi
    att_base = w2 * Ra + w3 * Pa + w4 * psi

    for r_idx in range(num_restarts):
        # Initialize x uniformly or with random Dirichlet perturbation
        if r_idx == 0:
            init_x = np.full(n, min(1.0, float(m) / n), dtype=float)
        else:
            raw_init = rng.uniform(0.0, 1.0, size=n)
            init_x = project_to_capped_simplex(raw_init * (float(m) / np.sum(raw_init)), float(m))

        x_param = torch.tensor(init_x, dtype=torch.float32, requires_grad=True)

        for _ in range(num_iterations):
            # Compute softmax attack probabilities q_i(x)
            # exponent = w1 * x + att_base
            att_exp = w1 * x_param + att_base
            # Stable log-sum-exp softmax
            q = torch.softmax(att_exp, dim=0)

            # Defender expected utility: sum_i q_i * (x_i * Rd_i + (1 - x_i) * Pd_i)
            def_u = x_param * Rd + (1.0 - x_param) * Pd
            expected_utility = torch.sum(q * def_u)

            # Gradient ascent
            expected_utility.backward()  # type: ignore[no-untyped-call]

            with torch.no_grad():
                grad = x_param.grad
                if grad is not None:
                    # Take gradient step
                    new_x_np = x_param.detach().numpy() + lr * grad.numpy()
                    # Project back onto capped simplex
                    proj_x = project_to_capped_simplex(new_x_np, float(m))
                    x_param.copy_(torch.tensor(proj_x, dtype=torch.float32))
                    grad.zero_()

        # Evaluate final utility for this restart
        with torch.no_grad():
            final_att_exp = w1 * x_param + att_base
            final_q = torch.softmax(final_att_exp, dim=0)
            final_def_u = x_param * Rd + (1.0 - x_param) * Pd
            final_val = float(torch.sum(final_q * final_def_u).item())
            final_x_np = x_param.detach().numpy()
            final_q_np = final_q.detach().numpy()

        restart_values.append(final_val)

        if final_val > best_val:
            best_val = final_val
            best_x = final_x_np.copy()
            best_q = final_q_np.copy()

    restart_std = float(np.std(restart_values)) if len(restart_values) > 1 else 0.0

    return SUQRResult(
        defender_value=best_val,
        coverage=best_x,
        attack_probabilities=best_q,
        restart_values=restart_values,
        restart_std=restart_std,
    )
