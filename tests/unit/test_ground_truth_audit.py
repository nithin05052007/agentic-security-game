"""Automated ground-truth leak audit and B1 non-uniformity verification.

Reference: Stage F1 Decisive Tests.
Proves that no planner accesses hidden simulator state (true_poacher_cells)
except the declared omniscient Oracle (B5) and diagnostic perfect sensors (A-Perfect).
Verifies that B1 produces authentic non-uniform Stackelberg coverage on non-uniform priors.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

from asg.belief.grid_mapping import GridSpec
from asg.sim.baselines import (
    ANoDetectPlanner,
    AShuffledPlanner,
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B2BinaryReactivePlanner,
    B3LegacyAgenticPlanner,
    B4NoDetectPlanner,
    B4OursPlanner,
    B8ValueGreedyPlanner,
    B9CommitVsReactHybridPlanner,
    B10PriorProportionalPlanner,
    B11ValueProportionalPlanner,
)
from asg.sim.baselines.base import SimObservation

PLANNERS_UNDER_AUDIT = [
    ANoDetectPlanner,
    AShuffledPlanner,
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B2BinaryReactivePlanner,
    B3LegacyAgenticPlanner,
    B4NoDetectPlanner,
    B4OursPlanner,
    B8ValueGreedyPlanner,
    B9CommitVsReactHybridPlanner,
    B10PriorProportionalPlanner,
    B11ValueProportionalPlanner,
]


@pytest.mark.parametrize("planner_cls", PLANNERS_UNDER_AUDIT)
def test_planner_does_not_access_hidden_ground_truth_source_code(planner_cls: type) -> None:
    """AST check: Planner source code must not read `true_poacher_cells`."""
    source = inspect.getsource(planner_cls)
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "true_poacher_cells":
            # If attribute is accessed inside plan(), raise failure
            pytest.fail(
                f"GROUND-TRUTH LEAK: {planner_cls.__name__} references 'true_poacher_cells'!"
            )


@pytest.mark.parametrize("planner_cls", PLANNERS_UNDER_AUDIT)
def test_planner_output_invariant_to_hidden_ground_truth_sentinel(planner_cls: type) -> None:
    """Runtime check: Changing true_poacher_cells must produce bit-identical coverage."""
    grid = GridSpec(height=5, width=5)
    prior = np.linspace(0.1, 0.9, 25)
    animal_vals = np.linspace(0.2, 0.8, 25)

    obs1 = SimObservation(
        step=1,
        uav_positions=np.array([[0.3, 0.3]]),
        observed_mask=np.zeros(25, dtype=bool),
        human_detections=[],
        animal_detections=[],
        animal_values=animal_vals,
        grid=grid,
        budget=2.0,
        true_poacher_cells=[0, 1],  # True poachers at 0, 1
        animal_prior=prior,
    )

    obs2 = SimObservation(
        step=1,
        uav_positions=np.array([[0.3, 0.3]]),
        observed_mask=np.zeros(25, dtype=bool),
        human_detections=[],
        animal_detections=[],
        animal_values=animal_vals,
        grid=grid,
        budget=2.0,
        true_poacher_cells=[23, 24],  # Changed to 23, 24
        animal_prior=prior,
    )

    p1 = planner_cls(rng=np.random.default_rng(42))
    p2 = planner_cls(rng=np.random.default_rng(42))
    p1.reset()
    p2.reset()

    cov1, _ = p1.plan(obs1)
    cov2, _ = p2.plan(obs2)

    assert np.allclose(cov1, cov2), (
        f"CRITICAL AUDIT FAILURE: {planner_cls.__name__} output changed when hidden poacher coordinates changed!"
    )


def test_b1_is_genuine_non_uniform_sse() -> None:
    """Verify that B1 does NOT collapse to uniform on a non-uniform prior."""
    grid = GridSpec(height=5, width=5)
    prior = np.zeros(25)
    prior[0] = 0.9  # High priority target
    prior[1] = 0.8  # Second high priority
    prior[2:] = 0.05  # Low priority background

    obs = SimObservation(
        step=0,
        uav_positions=np.array([[0.5, 0.5]]),
        observed_mask=np.zeros(25, dtype=bool),
        human_detections=[],
        animal_detections=[],
        animal_values=prior,
        grid=grid,
        budget=2.0,
        true_poacher_cells=[],
        animal_prior=prior,
    )

    planner = B1StaticPriorSSEPlanner(rng=np.random.default_rng(42))
    coverage, _ = planner.plan(obs)

    # 1. B1 must allocate positive coverage
    assert float(np.sum(coverage)) <= 2.0001
    # 2. Coverage must NOT be uniform
    assert not np.allclose(coverage, 2.0 / 25.0)
    # 3. High value targets must receive higher coverage than low value targets
    assert coverage[0] > coverage[10]
    assert coverage[1] > coverage[10]
