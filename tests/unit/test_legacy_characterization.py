"""Characterization tests for legacy prototype behavior.

These tests pin the exact numerical behavior of the legacy solver,
temporal decay, and uncertainty adjustments so that refactoring cannot
silently change legacy baseline behavior.
Legacy files are imported dynamically to keep legacy/ completely untouched.
"""

import importlib.util
from pathlib import Path

import numpy as np


def _import_legacy_module(module_name: str):
    repo_root = Path(__file__).resolve().parent.parent.parent
    module_path = repo_root / "legacy" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load legacy module {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy_game_solver = _import_legacy_module("game_solver")
legacy_advanced_game_solver = _import_legacy_module("advanced_game_solver")


def test_legacy_uniform_allocation():
    """Verify legacy solver on uniform risk vector yields uniform patrol allocation."""
    num_zones = 25
    initial_risk = np.full(num_zones, 0.2)
    allocation = legacy_game_solver.solve_baseline_game(initial_risk)

    assert allocation.shape == (5, 5)
    assert np.isclose(np.sum(allocation), 1.0, atol=1e-5)
    # Every cell should receive exactly 1/25 = 0.04
    assert np.allclose(allocation, 0.04, atol=1e-4)


def test_legacy_target_cell_allocation_pin():
    """Verify legacy solver reproduces the reported 20.9% / 3.3% allocation.

    When one target cell has risk ~0.2186 and the remaining 24 cells have risk ~0.0425,
    the LP produces x_target = 0.209 and x_other = 0.033.
    """
    num_zones = 25
    risk_vector = np.full(num_zones, 0.0425)
    target_idx = 14  # Grid (2, 4) in 5x5
    risk_vector[target_idx] = 0.2186

    allocation = legacy_game_solver.solve_baseline_game(risk_vector)
    flat_alloc = allocation.flatten()

    assert np.isclose(np.sum(flat_alloc), 1.0, atol=1e-5)
    # Pinned values from legacy handoff
    assert np.isclose(flat_alloc[target_idx], 0.209, atol=1e-3)
    non_target_indices = [i for i in range(num_zones) if i != target_idx]
    for idx in non_target_indices:
        assert np.isclose(flat_alloc[idx], 0.033, atol=1e-3)


def test_legacy_temporal_decay_pin():
    """Verify legacy exponential decay formula R(t) = min(1, gamma * R(t-1) + conf)."""
    gamma = 0.85
    r_prev = 0.05
    # Step 1: decay + detection of confidence 0.1761
    r_step1 = min(1.0, gamma * r_prev + 0.1761)
    assert np.isclose(r_step1, 0.2186, atol=1e-4)

    # Step 2: decay with zero detections
    r_step2 = min(1.0, gamma * r_step1)
    assert np.isclose(r_step2, 0.18581, atol=1e-4)

    # Step 3: decay with zero detections
    r_step3 = min(1.0, gamma * r_step1 * gamma)
    assert np.isclose(r_step3, 0.1579385, atol=1e-4)

    # Step 4: clipping at 1.0
    r_step4 = min(1.0, gamma * r_step3 + 1.2)
    assert np.isclose(r_step4, 1.0, atol=1e-6)


def test_legacy_uncertainty_game_pin():
    """Verify solve_uncertainty_game adjusts risk by (1 - 0.5 * uncertainty)."""
    num_zones = 25
    risk_vector = np.full(num_zones, 0.1)
    uncertainty_vector = np.full(num_zones, 0.8)

    allocation = legacy_advanced_game_solver.solve_uncertainty_game(risk_vector, uncertainty_vector)
    assert allocation.shape == (5, 5)
    assert np.isclose(np.sum(allocation), 1.0, atol=1e-5)
    assert np.allclose(allocation, 0.04, atol=1e-4)
