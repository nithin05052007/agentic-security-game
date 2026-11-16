"""Unit tests for statistical evaluation utilities (Bootstrap CIs, Wilcoxon, Holm, Effect Sizes)."""

from __future__ import annotations

import numpy as np
import pytest

from asg.eval.stats import (
    compute_bootstrap_ci,
    compute_effect_size,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)


def test_bootstrap_ci_coverage() -> None:
    """Verify bootstrap confidence interval contains the true population mean."""
    rng = np.random.default_rng(42)
    # True population mean = 10.0, normal with std = 2.0
    sample = rng.normal(10.0, 2.0, size=100)

    mean, lower, upper = compute_bootstrap_ci(sample, num_bootstraps=2000, ci=0.95, seed=42)

    assert lower < mean < upper
    assert 9.0 <= lower <= 10.0
    assert 10.0 <= upper <= 11.0


def test_paired_wilcoxon_test_significance() -> None:
    """Verify paired Wilcoxon detects significant difference between matched samples."""
    rng = np.random.default_rng(123)
    baseline = rng.uniform(0.3, 0.5, size=30)
    ours = baseline + rng.uniform(0.1, 0.2, size=30)  # Consistently better

    stat, p_val = paired_wilcoxon_test(ours, baseline, alternative="greater")
    assert p_val < 0.001
    assert stat > 0


def test_holm_bonferroni_correction() -> None:
    """Verify Holm-Bonferroni step-down correction adjusts p-values correctly."""
    # 4 hypothesis tests: two highly significant, two insignificant
    raw_p = [0.001, 0.02, 0.40, 0.80]

    rejected, adjusted_p = holm_bonferroni_correction(raw_p)

    # For rank 1 (0.001): adjusted = 4 * 0.001 = 0.004 -> rejected
    assert rejected[0] is True
    assert pytest.approx(adjusted_p[0], abs=1e-5) == 0.004

    # For rank 2 (0.02): adjusted = max(0.004, 3 * 0.02) = 0.06 -> not rejected at 0.05
    assert rejected[1] is False
    assert pytest.approx(adjusted_p[1], abs=1e-5) == 0.06

    assert rejected[2] is False
    assert rejected[3] is False


def test_effect_size_computation() -> None:
    """Verify Cohen's d and Cliff's delta calculations."""
    sample_a = [10.0, 11.0, 12.0, 13.0, 14.0]
    sample_b = [8.0, 9.0, 10.0, 11.0, 12.0]

    d = compute_effect_size(sample_a, sample_b, metric="cohen_d")
    delta = compute_effect_size(sample_a, sample_b, metric="cliffs_delta")

    assert d > 0.8  # Large effect size
    assert 0.0 < delta <= 1.0
