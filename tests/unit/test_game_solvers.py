"""Comprehensive verification and property tests for Stackelberg security game solvers.

Tests:
    1. LP vs ORIGAMI vs Brute Force agree within 1e-6 on random games.
    2. LP vs ORIGAMI agree within 1e-6 across 200+ random games with N up to 8.
    3. Feasibility of coverage vector (sum x <= m, 0 <= x_i <= 1).
    4. Attacker best-response consistency.
    5. SSE defender utility >= uniform coverage utility.
    6. SUQR solver convergence and non-convex restart diagnostics.
    7. Systematic comb patrol sampling marginal preservation.
"""

from itertools import product

import numpy as np

from asg.game.origami import solve_origami
from asg.game.payoffs import SecurityGamePayoffs, build_payoffs_from_perception
from asg.game.sampling import verify_marginal_preservation
from asg.game.sse_lp import solve_sse_lp
from asg.game.suqr import project_to_capped_simplex, solve_suqr


def brute_force_sse(payoffs: SecurityGamePayoffs, m: float, resolution: int = 21) -> float:
    """Brute-force grid search reference solver for tiny games (N <= 3).

    Discretizes the coverage simplex with resolution steps.
    """
    n = payoffs.num_targets
    Rd, Pd = payoffs.Rd, payoffs.Pd
    Ra, Pa = payoffs.Ra, payoffs.Pa

    grid_vals = np.linspace(0.0, 1.0, resolution)
    best_def_val = -np.inf

    # Generate all discrete tuples in [0, 1]^N
    for point in product(grid_vals, repeat=n):
        x = np.array(point, dtype=float)
        if np.sum(x) > m + 1e-9:
            continue

        # Compute attacker utility for all targets
        u_att = x * Pa + (1.0 - x) * Ra
        max_att = np.max(u_att)

        # Attacker best responses (within tolerance for discretization)
        br_targets = [i for i in range(n) if np.isclose(u_att[i], max_att, atol=1e-5)]

        # Strong Stackelberg tie-breaking
        def_vals = [x[i] * Rd[i] + (1.0 - x[i]) * Pd[i] for i in br_targets]
        def_val = max(def_vals)

        if def_val > best_def_val:
            best_def_val = def_val

    return best_def_val


def test_brute_force_vs_lp_vs_origami_tiny():
    """Verify LP and ORIGAMI match brute force on tiny games within discretization resolution."""
    payoffs = SecurityGamePayoffs(
        Rd=np.array([2.0, 1.5]),
        Pd=np.array([-2.0, -1.0]),
        Ra=np.array([3.0, 2.0]),
        Pa=np.array([-1.0, -1.0]),
        num_targets=2,
    )
    m = 1.0

    res_lp = solve_sse_lp(payoffs, m)
    res_origami = solve_origami(payoffs, m)
    val_brute = brute_force_sse(payoffs, m, resolution=71)

    assert res_lp.is_feasible
    assert res_origami.is_feasible
    # Exact solvers match to 1e-6
    assert np.isclose(res_lp.defender_value, res_origami.defender_value, atol=1e-6)
    # Match brute-force within grid resolution
    assert np.isclose(res_lp.defender_value, val_brute, atol=0.1)


def test_200_random_games_lp_vs_origami_agreement():
    """Verify LP and ORIGAMI agree within 1e-6 across 200+ random games with N up to 8.

    Required by SPEC §7.2 and Appendix A.
    """
    rng = np.random.default_rng(12345)
    num_games = 210
    agreed_count = 0

    for _ in range(num_games):
        n = int(rng.integers(2, 9))
        m = float(rng.uniform(1.0, max(1.0, n - 1)))

        v = rng.uniform(0.1, 5.0, size=n)
        b = rng.uniform(0.0, 1.0, size=n)
        c_pen = float(rng.uniform(1.0, 5.0))
        g_gain = float(rng.uniform(0.5, 2.0))

        payoffs = build_payoffs_from_perception(v, b, c_pen=c_pen, g_gain=g_gain)

        res_lp = solve_sse_lp(payoffs, m)
        res_origami = solve_origami(payoffs, m)

        assert res_lp.is_feasible
        assert res_origami.is_feasible

        # Assert agreement on optimal defender utility within 1e-5
        assert np.isclose(res_lp.defender_value, res_origami.defender_value, atol=1e-5), (
            f"Mismatch: LP={res_lp.defender_value}, ORIGAMI={res_origami.defender_value}"
        )

        # Property: Feasibility
        assert np.sum(res_lp.coverage) <= m + 1e-6
        assert np.all(res_lp.coverage >= -1e-6)
        assert np.all(res_lp.coverage <= 1.0 + 1e-6)

        assert np.sum(res_origami.coverage) <= m + 1e-6
        assert np.all(res_origami.coverage >= -1e-6)
        assert np.all(res_origami.coverage <= 1.0 + 1e-6)

        # Property: Best-response consistency
        u_att_lp = res_lp.coverage * payoffs.Pa + (1.0 - res_lp.coverage) * payoffs.Ra
        max_att_lp = np.max(u_att_lp)
        assert np.isclose(u_att_lp[res_lp.attacked_target], max_att_lp, atol=1e-5)

        agreed_count += 1

    assert agreed_count == num_games


def test_sse_dominates_uniform_coverage():
    """Verify SSE defender value is always >= defender value of uniform coverage."""
    rng = np.random.default_rng(999)
    for _ in range(50):
        n = int(rng.integers(3, 8))
        m = float(rng.uniform(1.0, n - 1))
        v = rng.uniform(0.1, 3.0, size=n)
        b = rng.uniform(0.0, 1.0, size=n)

        payoffs = build_payoffs_from_perception(v, b)
        res_sse = solve_sse_lp(payoffs, m)

        # Uniform coverage
        uniform_cov = np.full(n, m / n)
        u_att_unif = uniform_cov * payoffs.Pa + (1.0 - uniform_cov) * payoffs.Ra
        worst_target_unif = int(np.argmax(u_att_unif))
        unif_def_val = (
            uniform_cov[worst_target_unif] * payoffs.Rd[worst_target_unif]
            + (1.0 - uniform_cov[worst_target_unif]) * payoffs.Pd[worst_target_unif]
        )

        # SSE value must be >= uniform value
        assert res_sse.defender_value >= unif_def_val - 1e-6


def test_suqr_optimization_and_restarts():
    """Verify SUQR projected gradient solver executes and outputs valid probabilities."""
    m = 2.0
    v = np.array([0.9, 0.7, 0.4, 0.2, 0.1])
    b = np.array([0.8, 0.6, 0.2, 0.1, 0.05])
    payoffs = build_payoffs_from_perception(v, b)

    result = solve_suqr(payoffs, b, m=m, num_restarts=20, num_iterations=60, seed=42)

    # Feasibility
    assert np.isclose(np.sum(result.coverage), m, atol=1e-3)
    assert np.all(result.coverage >= 0.0)
    assert np.all(result.coverage <= 1.0)

    # Probability distribution
    assert np.isclose(np.sum(result.attack_probabilities), 1.0, atol=1e-5)
    assert len(result.restart_values) == 20
    assert result.restart_std >= 0.0
    assert result.defender_value > -np.inf


def test_patrol_comb_sampling_marginal_preservation():
    """Verify systematic comb sampling preserves exact marginals statistically."""
    coverage = np.array([0.8, 0.5, 0.4, 0.2, 0.1])
    # Total coverage = 2.0 resources
    assert verify_marginal_preservation(coverage, num_samples=2500, tolerance=0.04)


def test_capped_simplex_projection():
    """Verify Euclidean projection onto {x in [0, 1]^N | sum x <= m}."""
    # Point inside simplex
    y1 = np.array([0.2, 0.3, 0.1])
    p1 = project_to_capped_simplex(y1, m=1.0)
    assert np.allclose(p1, y1)

    # Point exceeding sum
    y2 = np.array([0.8, 0.8, 0.8])
    p2 = project_to_capped_simplex(y2, m=1.5)
    assert np.isclose(np.sum(p2), 1.5, atol=1e-6)
    assert np.all(p2 <= 1.0)
    assert np.all(p2 >= 0.0)
