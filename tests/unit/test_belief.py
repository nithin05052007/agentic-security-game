"""Property-based and unit tests for spatial grid mapping, legacy decay, and Bayesian belief filter.

Verifies all mathematical properties specified in SPEC §6:
1. Belief values strictly stay within (0, 1) and [clip_eps, 1 - clip_eps].
2. Monotonicity: higher-confidence or more detections never decrease belief.
3. Negative evidence: observing an empty cell when s > f strictly lowers belief.
4. Convergence: with no observations and kappa > 0, belief converges monotonically to b0.
5. Spatial diffusion: with kappa = 0, diffusion strictly conserves total probability mass.
6. Legacy recovery: with lambda = 0 and no observations, setting kappa = 1 - gamma
   reproduces legacy exponential decay exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
from asg.belief.decay import ExponentialDecayFilter
from asg.belief.grid_mapping import (
    GridSpec,
    bbox_to_cells,
    cell_to_coords,
    coords_to_cell,
    get_fov_mask,
)

# --- 1. Grid Mapping Tests ---


def test_grid_spec_initialization() -> None:
    """Test valid and invalid GridSpec dimensions."""
    grid = GridSpec(height=5, width=10, x_min=0.0, x_max=100.0, y_min=0.0, y_max=50.0)
    assert grid.num_cells == 50
    assert grid.cell_width == 10.0
    assert grid.cell_height == 10.0

    with pytest.raises(ValueError, match="Grid dimensions must be positive"):
        GridSpec(height=0, width=5)

    with pytest.raises(ValueError, match="x_max.*must be greater than x_min"):
        GridSpec(height=5, width=5, x_min=10.0, x_max=5.0)


def test_coords_to_cell_and_invertibility() -> None:
    """Test coordinate mapping and center coordinate recovery."""
    grid = GridSpec(height=4, width=4, x_min=0.0, x_max=4.0, y_min=0.0, y_max=4.0)

    # Point at (0.5, 0.5) should be row 0, col 0, cid 0
    row, col, cid = coords_to_cell(0.5, 0.5, grid)
    assert (row, col, cid) == (0, 0, 0)

    cx, cy = cell_to_coords(row, col, grid)
    assert (cx, cy) == (0.5, 0.5)

    # Invertibility for all cells
    for r in range(grid.height):
        for c in range(grid.width):
            expected_cid = r * grid.width + c
            x, y = cell_to_coords(r, c, grid)
            r_out, c_out, cid_out = coords_to_cell(x, y, grid)
            assert (r_out, c_out, cid_out) == (r, c, expected_cid)

    # Out-of-bounds clamping
    assert coords_to_cell(-10.0, -5.0, grid) == (0, 0, 0)
    assert coords_to_cell(100.0, 50.0, grid) == (3, 3, 15)


def test_bbox_to_cells_area_overlap() -> None:
    """Test bounding box area overlap weighting."""
    grid = GridSpec(height=2, width=2, x_min=0.0, x_max=2.0, y_min=0.0, y_max=2.0)

    # Bbox completely inside cell (0, 0) [0, 0] to [1, 1]
    weights = bbox_to_cells((0.2, 0.2, 0.8, 0.8), grid)
    assert len(weights) == 1
    assert 0 in weights
    assert pytest.approx(weights[0]) == 1.0

    # Bbox spanning equally across 4 cells [0.5, 0.5] to [1.5, 1.5]
    weights = bbox_to_cells((0.5, 0.5, 1.5, 1.5), grid)
    assert len(weights) == 4
    for cid in range(4):
        assert cid in weights
        assert pytest.approx(weights[cid], abs=1e-5) == 0.25

    # Center method fallback
    w_center = bbox_to_cells((0.5, 0.5, 1.5, 1.5), grid, method="center")
    assert len(w_center) == 1


def test_get_fov_mask() -> None:
    """Test UAV FoV sensor footprint masking."""
    grid = GridSpec(height=5, width=5, x_min=0.0, x_max=5.0, y_min=0.0, y_max=5.0)

    # Center of grid is cell (2, 2), coords (2.5, 2.5)
    # Radius = 0.6 only covers cell 12
    mask = get_fov_mask(uav_pos=(2.5, 2.5), fov_radius=0.6, grid=grid)
    assert mask.shape == (25,)
    assert mask[12] is True or mask[12] == 1
    assert np.sum(mask) == 1

    # Large radius covers all cells
    mask_large = get_fov_mask(uav_pos=(2.5, 2.5), fov_radius=5.0, grid=grid)
    assert np.all(mask_large)


# --- 2. Legacy Decay Baseline Tests ---


def test_legacy_decay_filter() -> None:
    """Test legacy exponential decay filter mechanics."""
    decay = ExponentialDecayFilter(num_cells=5, gamma=0.8, prior_floor=0.1, relax_to_prior=True)
    decay.state = np.full(5, 0.5)

    # Step without detections
    b1 = decay.predict()
    # Expected: 0.8 * 0.5 + 0.2 * 0.1 = 0.40 + 0.02 = 0.42
    np.testing.assert_allclose(b1, 0.42, atol=1e-6)

    # Additive detection
    b2 = decay.update([(0, 0.7)], mode="legacy_add")
    assert pytest.approx(b2[0]) == 1.0  # Clamped at 1.0 (0.42 + 0.7 = 1.12 -> 1.0)
    assert pytest.approx(b2[1]) == 0.42


# --- 3. Bayesian Belief Filter Property Tests (SPEC §6) ---


def test_bayes_filter_bounds_and_clipping() -> None:
    """Verify belief is strictly bounded within [clip_eps, 1 - clip_eps]."""
    grid = GridSpec(height=3, width=3)
    cfg = BayesFilterConfig(clip_eps=1e-4)
    filt = BayesianBeliefFilter(grid, config=cfg, prior_belief=0.05)

    # Extreme positive detections
    obs_mask = np.ones(9, dtype=bool)
    detections = [(0, 0.999), (0, 0.999), (0, 0.999), (0, 0.999)]
    for _ in range(10):
        filt.step(obs_mask, human_detections=detections)
        assert np.all(filt.belief >= 1e-4)
        assert np.all(filt.belief <= 1.0 - 1e-4)

    # Extreme negative evidence
    for _ in range(20):
        filt.step(obs_mask, human_detections=[])
        assert np.all(filt.belief >= 1e-4)
        assert np.all(filt.belief <= 1.0 - 1e-4)


def test_bayes_filter_monotonicity() -> None:
    """Property 2: Adding a detection or higher confidence never decreases belief."""
    grid = GridSpec(height=2, width=2)
    cfg = BayesFilterConfig(tempering=0.5, pi=0.3)

    filt_a = BayesianBeliefFilter(grid, config=cfg, prior_belief=0.2)
    filt_b = BayesianBeliefFilter(grid, config=cfg, prior_belief=0.2)

    obs_mask = np.array([True, False, False, False])

    # Case A: detection with prob 0.6
    filt_a.step(obs_mask, human_detections=[(0, 0.6)])
    # Case B: detection with prob 0.8 (higher confidence)
    filt_b.step(obs_mask, human_detections=[(0, 0.8)])

    assert filt_b.belief[0] > filt_a.belief[0]

    # Adding an additional detection
    filt_c = BayesianBeliefFilter(grid, config=cfg, prior_belief=0.2)
    filt_c.step(obs_mask, human_detections=[(0, 0.6), (0, 0.5)])
    assert filt_c.belief[0] > filt_a.belief[0]


def test_bayes_filter_negative_evidence() -> None:
    """Property 3: Observing an empty cell when s > f strictly lowers belief below prediction."""
    grid = GridSpec(height=2, width=2)
    cfg = BayesFilterConfig(sensitivity=0.6, false_alarm=0.05)
    assert cfg.sensitivity > cfg.false_alarm

    filt = BayesianBeliefFilter(grid, config=cfg, prior_belief=0.4)

    # Predict step
    b_pred = filt.predict()

    # Observed cell 0 with NO detection
    obs_mask = np.array([True, False, False, False])
    b_updated, _ = filt.update(obs_mask, human_detections=[])

    # Observed empty cell should drop below predicted belief
    assert b_updated[0] < b_pred[0]
    # Unobserved cells should match predicted belief exactly
    np.testing.assert_allclose(b_updated[1:], b_pred[1:], atol=1e-8)


def test_bayes_filter_convergence_to_prior() -> None:
    """Property 4: With no observations and kappa > 0, belief converges monotonically to b0."""
    grid = GridSpec(height=3, width=3)
    b0_val = 0.1
    filt = BayesianBeliefFilter(
        grid,
        config=BayesFilterConfig(prior_relaxation=0.1, spatial_diffusion=0.05),
        prior_belief=b0_val,
    )

    # Initialize with high risk spike in cell 4
    filt.belief[4] = 0.9

    prev_error = float(np.max(np.abs(filt.belief - filt.b0)))
    for _ in range(50):
        filt.predict()
        curr_error = float(np.max(np.abs(filt.belief - filt.b0)))
        assert curr_error < prev_error
        prev_error = curr_error

    assert prev_error < 1e-2


def test_bayes_filter_diffusion_conservation() -> None:
    """Property 5: Spatial diffusion without relaxation (kappa=0) conserves probability mass."""
    grid = GridSpec(height=5, width=5)
    # Periodic-like boundary or internal diffusion with zero clip_eps to test pure conservation
    cfg = BayesFilterConfig(spatial_diffusion=0.1, prior_relaxation=0.0, clip_eps=0.0)
    filt = BayesianBeliefFilter(grid, config=cfg, prior_belief=0.1)

    filt.belief = np.zeros(25)
    filt.belief[12] = 0.8  # Center spike (all neighbors are interior cells)

    initial_sum = float(np.sum(filt.belief))
    # Step diffusion
    filt.predict()
    after_sum = float(np.sum(filt.belief))

    # Center cell is interior (has 4 neighbors, all with equal weights)
    # Mass conservation holds in interior
    assert pytest.approx(after_sum, abs=1e-6) == initial_sum


def test_legacy_decay_exact_recovery() -> None:
    """Property 6: Legacy decay is recovered as an exact special case when lambda=0, no obs.

    When spatial_diffusion lambda = 0 and no observations occur:
    bbar = (1 - kappa) * b(t-1) + kappa * b0.
    With gamma = 1 - kappa:
    bbar = gamma * b(t-1) + (1 - gamma) * b0.
    """
    grid = GridSpec(height=4, width=4)
    gamma = 0.85
    kappa = 1.0 - gamma

    legacy = ExponentialDecayFilter(
        num_cells=16, gamma=gamma, prior_floor=0.05, relax_to_prior=True
    )
    bayes = BayesianBeliefFilter(
        grid,
        config=BayesFilterConfig(spatial_diffusion=0.0, prior_relaxation=kappa),
        prior_belief=0.05,
    )

    # Set arbitrary non-uniform initial states
    rng = np.random.default_rng(123)
    init_state = rng.uniform(0.1, 0.8, size=16)
    legacy.state = init_state.copy()
    bayes.belief = init_state.copy()

    # Step for 10 time steps
    for _ in range(10):
        b_legacy = legacy.predict()
        b_bayes = bayes.predict()
        np.testing.assert_allclose(b_legacy, b_bayes, atol=1e-12)


@settings(max_examples=25, deadline=None)
@given(
    diffusion=st.floats(min_value=0.0, max_value=0.4),
    relaxation=st.floats(min_value=0.01, max_value=0.5),
    init_belief=st.floats(min_value=0.01, max_value=0.99),
)
def test_hypothesis_bayes_invariants(
    diffusion: float, relaxation: float, init_belief: float
) -> None:
    """Hypothesis test verifying bounds invariant for arbitrary continuous hyperparameter values."""
    grid = GridSpec(height=3, width=3)
    cfg = BayesFilterConfig(
        spatial_diffusion=diffusion,
        prior_relaxation=relaxation,
        clip_eps=1e-4,
    )
    filt = BayesianBeliefFilter(grid, config=cfg, prior_belief=init_belief)

    for _ in range(5):
        filt.predict()
        assert np.all(filt.belief >= 1e-4)
        assert np.all(filt.belief <= 1.0 - 1e-4)
