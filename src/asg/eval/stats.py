"""Statistical analysis utilities: Bootstrap CIs, paired Wilcoxon, Holm correction, and effect sizes.

Reference:
    SPEC.md §9 (Simulation experiments: >= 20 seeds; report mean with 95% bootstrap CI;
    paired Wilcoxon signed-rank tests with Holm correction for multiple comparisons;
    report effect sizes).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import stats


def compute_bootstrap_ci(
    data: np.ndarray | list[float],
    num_bootstraps: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute non-parametric percentile bootstrap confidence interval for the mean.

    Args:
        data: 1D array of sample values.
        num_bootstraps: Number of bootstrap resamples (default 2,000).
        ci: Confidence level in (0, 1) (default 0.95).
        seed: Random seed for deterministic bootstrap sampling.

    Returns:
        Tuple of (sample_mean, ci_lower, ci_upper).
    """
    arr = np.asarray(data, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    if len(arr) == 1:
        v = float(arr[0])
        return v, v, v

    rng = np.random.default_rng(seed)
    n = len(arr)
    # Resample with replacement
    indices = rng.integers(0, n, size=(num_bootstraps, n))
    bootstrap_means = np.mean(arr[indices], axis=1)

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(bootstrap_means, 100.0 * alpha))
    upper = float(np.percentile(bootstrap_means, 100.0 * (1.0 - alpha)))
    mean = float(np.mean(arr))

    return mean, lower, upper


def paired_wilcoxon_test(
    sample_a: np.ndarray | list[float],
    sample_b: np.ndarray | list[float],
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> tuple[float, float]:
    """Execute non-parametric paired Wilcoxon signed-rank test.

    Args:
        sample_a: First paired condition (e.g. Ours).
        sample_b: Second paired condition (e.g. Baseline).
        alternative: Test hypothesis direction ('two-sided', 'greater', 'less').

    Returns:
        Tuple of (statistic, p_value).
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)

    if len(a) != len(b):
        raise ValueError(f"Paired samples must have identical length, got {len(a)} vs {len(b)}")

    diff = a - b
    # Check if all differences are zero
    if np.all(diff == 0.0):
        return 0.0, 1.0

    try:
        res = stats.wilcoxon(a, b, alternative=alternative)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return 0.0, 1.0


def holm_bonferroni_correction(
    p_values: list[float] | np.ndarray,
) -> tuple[list[bool], list[float]]:
    """Apply step-down Holm-Bonferroni correction for multiple hypothesis testing.

    Controls the Family-Wise Error Rate (FWER) across multiple baseline comparisons.

    Args:
        p_values: List or array of raw p-values.

    Returns:
        Tuple of (rejected_flags, adjusted_p_values).
    """
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return [], []

    # Sort p-values ascending
    sort_idx = np.argsort(p_arr)
    sorted_p = p_arr[sort_idx]

    adjusted_sorted: np.ndarray = np.empty(m, dtype=np.float64)
    for k in range(m):
        rank = k + 1
        adj = (m - rank + 1) * sorted_p[k]
        adjusted_sorted[k] = min(1.0, adj)

    # Enforce monotonicity: adjusted_p[k] = max(adjusted_p[k], adjusted_p[k-1])
    for k in range(1, m):
        adjusted_sorted[k] = max(adjusted_sorted[k], adjusted_sorted[k - 1])
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    # Invert sorting back to original order
    adjusted_p: np.ndarray = np.empty(m, dtype=np.float64)
    adjusted_p[sort_idx] = adjusted_sorted

    rejected = [bool(p < 0.05) for p in adjusted_p]
    return rejected, [float(p) for p in adjusted_p]


def compute_effect_size(
    sample_a: np.ndarray | list[float],
    sample_b: np.ndarray | list[float],
    metric: Literal["cohen_d", "cliffs_delta"] = "cohen_d",
) -> float:
    """Calculate standardized statistical effect size between two groups.

    Args:
        sample_a: Experimental condition.
        sample_b: Control / baseline condition.
        metric: 'cohen_d' (parametric) or 'cliffs_delta' (non-parametric rank-based).

    Returns:
        Computed effect size value.
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)

    if metric == "cohen_d":
        n_a, n_b = len(a), len(b)
        if n_a < 2 or n_b < 2:
            return 0.0
        s_a, s_b = np.var(a, ddof=1), np.var(b, ddof=1)
        pooled_std = np.sqrt(((n_a - 1) * s_a + (n_b - 1) * s_b) / (n_a + n_b - 2))
        if pooled_std <= 1e-9:
            return 0.0
        return float((np.mean(a) - np.mean(b)) / pooled_std)

    elif metric == "cliffs_delta":
        n_a, n_b = len(a), len(b)
        if n_a == 0 or n_b == 0:
            return 0.0
        # Count pairwise comparisons
        more = sum(float(np.sum(x > b)) for x in a)
        less = sum(float(np.sum(x < b)) for x in a)
        return float((more - less) / (n_a * n_b))

    else:
        raise ValueError(f"Unknown metric '{metric}'")
