import numpy as np

from asg.game.origami import solve_origami
from asg.game.payoffs import build_security_game_payoffs


def test_variant_a_payoffs_ignore_belief():
    """Verify that under Variant A (Ra = v), belief does not enter payoffs or coverage."""
    n = 25
    values = np.linspace(0.1, 1.0, n)
    b1 = np.full(n, 0.05)
    b2 = np.linspace(0.01, 0.99, n)

    p1 = build_security_game_payoffs(values, threat_beliefs=b1, variant_a=True)
    p2 = build_security_game_payoffs(values, threat_beliefs=b2, variant_a=True)

    # Assert payoffs are identical despite completely different threat beliefs
    assert np.allclose(p1.Ra, p2.Ra)
    assert np.allclose(p1.Pa, p2.Pa)
    assert np.allclose(p1.Rd, p2.Rd)
    assert np.allclose(p1.Pd, p2.Pd)

    # Assert SSE coverage is identical
    cov1 = solve_origami(p1, m=2.0).coverage
    cov2 = solve_origami(p2, m=2.0).coverage
    assert np.allclose(cov1, cov2)


def test_variant_main_payoffs_depend_on_belief():
    """Verify that under Variant Main, belief changes Ra and SSE coverage."""
    n = 25
    values = np.linspace(0.1, 1.0, n)
    b1 = np.full(n, 0.05)
    b2 = np.linspace(0.01, 0.99, n)

    p1 = build_security_game_payoffs(values, threat_beliefs=b1, variant_a=False)
    p2 = build_security_game_payoffs(values, threat_beliefs=b2, variant_a=False)

    assert not np.allclose(p1.Ra, p2.Ra)

    cov1 = solve_origami(p1, m=2.0).coverage
    cov2 = solve_origami(p2, m=2.0).coverage
    assert not np.allclose(cov1, cov2)
