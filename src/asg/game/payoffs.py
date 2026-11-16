"""Payoff models and perception-to-game mappings for Stackelberg security games.

References:
    SPEC.md §7.1 (Payoffs):
        Defender: U^d_i(x) = x_i * Rd_i + (1 - x_i) * Pd_i     (Rd_i >= 0 > Pd_i)
        Attacker: U^a_i(x) = x_i * Pa_i + (1 - x_i) * Ra_i     (Pa_i < 0 < Ra_i)
        Ra_i = v_i * (eps + (1 - eps) * b_i)
        Pa_i = -c_pen
        Rd_i = +g * v_i
        Pd_i = -v_i
    Decision D4 (Payoff mapping).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SecurityGamePayoffs:
    """Payoff structure for an N-target Stackelberg security game.

    Attributes:
        Rd: Defender reward if covered target is attacked. Shape (N,), Rd_i >= 0.
        Pd: Defender penalty if uncovered target is attacked. Shape (N,), Pd_i < 0.
        Ra: Attacker reward if uncovered target is attacked. Shape (N,), Ra_i > 0.
        Pa: Attacker penalty if covered target is attacked. Shape (N,), Pa_i < 0.
        num_targets: Number of distinct target locations N.
    """

    Rd: np.ndarray
    Pd: np.ndarray
    Ra: np.ndarray
    Pa: np.ndarray
    num_targets: int

    def __post_init__(self) -> None:
        """Validate payoff dimensions and game-theoretic ordering constraints."""
        n = self.num_targets
        if len(self.Rd) != n or len(self.Pd) != n or len(self.Ra) != n or len(self.Pa) != n:
            raise ValueError(
                f"Payoff array lengths must match num_targets={n}. "
                f"Got Rd={len(self.Rd)}, Pd={len(self.Pd)}, Ra={len(self.Ra)}, Pa={len(self.Pa)}"
            )

        # Standard security game payoff ordering:
        # For defender: Rd_i >= Pd_i (better to cover attacked target than leave uncovered)
        # For attacker: Ra_i > Pa_i (better to attack uncovered target than get caught)
        if not np.all(self.Rd >= self.Pd):
            raise ValueError("Defender reward Rd must be >= penalty Pd for all targets.")
        if not np.all(self.Ra > self.Pa):
            raise ValueError("Attacker reward Ra must be > penalty Pa for all targets.")


def build_payoffs_from_perception(
    animal_values: np.ndarray,
    threat_beliefs: np.ndarray,
    c_pen: float = 2.0,
    g_gain: float = 1.0,
    epsilon: float = 0.1,
    variant_a: bool = False,
) -> SecurityGamePayoffs:
    """Construct Stackelberg security game payoffs from spatial perception signals.

    Implements SPEC.md §7.1:
        Ra_i = v_i * (eps + (1 - eps) * b_i)  [or Ra_i = v_i in Variant A]
        Pa_i = -c_pen
        Rd_i = +g * v_i
        Pd_i = -v_i

    Args:
        animal_values: Target biodiversity values v_i in [0, 1]. Shape (N,).
        threat_beliefs: Poacher presence probabilities b_i in [0, 1]. Shape (N,).
        c_pen: Attacker capture penalty constant > 0.
        g_gain: Defender gain multiplier for successful protection > 0.
        epsilon: Minimum baseline attacker reward scaling parameter in (0, 1].
        variant_a: If True, uses Variant A where Ra_i = v_i independent of belief.

    Returns:
        SecurityGamePayoffs object with validated payoffs.
    """
    v = np.asarray(animal_values, dtype=float)
    b = np.asarray(threat_beliefs, dtype=float)
    n = len(v)

    if len(b) != n:
        raise ValueError(f"animal_values length ({n}) must match threat_beliefs length ({len(b)})")

    # Add minimum floor to avoid zero-valued targets causing degenerate divisions
    v_eff = np.maximum(v, 1e-4)

    # Attacker utilities per SPEC §7.1
    if variant_a:
        # Variant A: Attacker reward reflects animal value only; belief enters SUQR
        Ra = v_eff.copy()
    else:
        # Main mapping: Attacker reward scales with animal value and poacher presence
        Ra = v_eff * (epsilon + (1.0 - epsilon) * b)

    Pa = np.full(n, -abs(c_pen), dtype=float)

    # Defender utilities per SPEC §7.1
    Rd = float(g_gain) * v_eff
    Pd = -v_eff.copy()

    return SecurityGamePayoffs(
        Rd=Rd,
        Pd=Pd,
        Ra=Ra,
        Pa=Pa,
        num_targets=n,
    )


# Backward-compatible alias
build_security_game_payoffs = build_payoffs_from_perception
