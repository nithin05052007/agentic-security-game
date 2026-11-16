"""Marginal-preserving discrete patrol sampler.

References:
    SPEC.md §7.5:
        "sample an actual patrol assignment whose per-cell marginals equal x
        (systematic/comb sampling), so the simulator uses realised patrols,
        not expectations."
"""

import numpy as np


def sample_patrol_comb(
    coverage: np.ndarray,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Sample a discrete patrol set whose marginal selection probabilities equal coverage vector x.

    Uses systematic comb sampling over the cumulative marginal line [0, sum(x)].
    Since 0 <= x_i <= 1 for all i, each interval [C_{i-1}, C_i) has length x_i <= 1,
    guaranteeing at most one comb tooth hits each cell, and P(i in patrol) = x_i.

    Args:
        coverage: Target coverage marginals x_i in [0, 1] with sum(x) <= m.
        rng: Optional NumPy random Generator.

    Returns:
        List of integer cell indices selected for patrol at this time step.
    """
    x = np.asarray(coverage, dtype=float)
    x = np.clip(x, 0.0, 1.0)
    total_m = float(np.sum(x))

    if total_m <= 1e-9:
        return []

    if rng is None:
        rng = np.random.default_rng()

    # Cumulative coverage intervals
    cum_x = np.cumsum(x)

    # Random offset u in [0, 1)
    u = float(rng.uniform(0.0, 1.0))

    # Number of resources to sample
    k_max = int(np.ceil(total_m))
    selected_indices: list[int] = []

    for k in range(k_max):
        tooth = u + float(k)
        if tooth >= total_m:
            break

        # Locate which cell interval contains the comb tooth
        idx = int(np.searchsorted(cum_x, tooth, side="right"))
        idx = min(idx, len(x) - 1)
        if idx not in selected_indices:
            selected_indices.append(idx)

    return selected_indices


def sample_comb_patrol(
    coverage: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample binary action vector A in {0, 1}^N whose marginals match coverage.

    Args:
        coverage: Target marginal coverage probabilities x_i in [0, 1].
        rng: Optional NumPy random generator.

    Returns:
        Binary numpy array of shape (N,) indicating covered cells.
    """
    indices = sample_patrol_comb(coverage, rng=rng)
    action = np.zeros(len(coverage), dtype=np.float64)
    action[indices] = 1.0
    return action


def verify_marginal_preservation(
    coverage: np.ndarray,
    num_samples: int = 2000,
    tolerance: float = 0.05,
    seed: int = 42,
) -> bool:
    """Verify statistically that sample_patrol_comb preserves marginal probabilities.

    Args:
        coverage: Target coverage vector x.
        num_samples: Number of Monte Carlo draws (default: 2000).
        tolerance: Maximum acceptable absolute error between empirical and true marginals.
        seed: Random seed.

    Returns:
        True if all empirical marginals match within tolerance.
    """
    x = np.asarray(coverage, dtype=float)
    n = len(x)
    counts = np.zeros(n, dtype=int)
    rng = np.random.default_rng(seed)

    for _ in range(num_samples):
        patrol = sample_patrol_comb(x, rng=rng)
        for idx in patrol:
            counts[idx] += 1

    empirical_marginals = counts / float(num_samples)
    max_error = float(np.max(np.abs(empirical_marginals - x)))
    return max_error <= tolerance
