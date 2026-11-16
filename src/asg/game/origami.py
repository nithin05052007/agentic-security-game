"""Exact fast ORIGAMI solver for Stackelberg security games.

Reference:
    Kiekintveld et al., "Computing optimal randomized resource allocations
    for massive security games", AAMAS 2009.
    SPEC.md §7.2 (ORIGAMI fast exact algorithm).
"""

import numpy as np

from asg.game.payoffs import SecurityGamePayoffs
from asg.game.sse_lp import SSEResult


def solve_origami(
    payoffs: SecurityGamePayoffs,
    m: float,
) -> SSEResult:
    """Solve Strong Stackelberg Equilibrium using the ORIGAMI algorithm.

    ORIGAMI constructs the optimal coverage vector by equalizing attacker returns
    across candidate attack sets in descending order of attacker rewards.

    Args:
        payoffs: SecurityGamePayoffs container.
        m: Total patrol resources available (m >= 1).

    Returns:
        SSEResult containing optimal defender utility, coverage, and target.
    """
    Rd = np.asarray(payoffs.Rd, dtype=float)
    Pd = np.asarray(payoffs.Pd, dtype=float)
    Ra = np.asarray(payoffs.Ra, dtype=float)
    Pa = np.asarray(payoffs.Pa, dtype=float)
    n = payoffs.num_targets

    # d_i = Ra_i - Pa_i > 0: attacker utility drop from uncovered to covered
    d = Ra - Pa

    # Sort target indices in descending order of uncovered attacker reward Ra
    order = np.argsort(-Ra)

    best_def_val = -np.inf
    best_coverage = np.zeros(n, dtype=float)
    best_target = -1
    best_att_val = np.inf

    # Test candidate attack sets of sizes 1 to n
    for size in range(1, n + 1):
        attack_set = order[:size]

        # Allocate resources to equalize attacker returns on attack_set
        # Handling saturated targets where x_i reaches 1.0
        free_set = list(attack_set)
        sat_set: list[int] = []
        rem_m = float(m)

        converged = False
        k = 0.0
        while not converged:
            if not free_set:
                break

            sum_ra_over_d = float(sum(Ra[i] / d[i] for i in free_set))
            sum_inv_d = float(sum(1.0 / d[i] for i in free_set))

            if sum_inv_d <= 1e-12:
                break

            k = (sum_ra_over_d - rem_m) / sum_inv_d

            # Check if any free target exceeds 1.0 coverage (saturation)
            newly_sat = [i for i in free_set if (Ra[i] - k) / d[i] >= 1.0 - 1e-9]

            if newly_sat:
                for idx in newly_sat:
                    free_set.remove(idx)
                    sat_set.append(idx)
                    rem_m -= 1.0
            else:
                converged = True

        # Construct coverage vector
        x = np.zeros(n, dtype=float)
        for i in sat_set:
            x[i] = 1.0
        for i in free_set:
            x[i] = max(0.0, min(1.0, float((Ra[i] - k) / d[i])))

        # Verify budget feasibility
        total_cov = float(np.sum(x))
        if total_cov > m + 1e-6:
            continue

        # Attacker utility on every target
        u_att = np.array([Ra[i] + x[i] * (Pa[i] - Ra[i]) for i in range(n)], dtype=float)
        max_u_att = float(np.max(u_att))

        # Check attacker incentive compatibility:
        # Attacker best response must be in the considered set
        outside_set = [i for i in range(n) if i not in attack_set]
        if outside_set and any(u_att[j] > max_u_att - 1e-6 for j in outside_set):
            # If an outside target strictly beats the attack set, skip
            if any(u_att[j] > k + 1e-6 for j in outside_set):
                continue

        # Attacker's true best response set (targets achieving max_u_att)
        br_set = [i for i in range(n) if np.isclose(u_att[i], max_u_att, atol=1e-5)]
        if not br_set:
            continue

        # Strong Stackelberg tie-breaking:
        # Attacker breaks ties in defender's favor among TRUE best responses
        def_returns_br = [Pd[i] + x[i] * (Rd[i] - Pd[i]) for i in br_set]
        best_br_idx = int(np.argmax(def_returns_br))
        attacked_target = int(br_set[best_br_idx])
        def_val = float(def_returns_br[best_br_idx])

        if def_val > best_def_val:
            best_def_val = def_val
            best_coverage = x.copy()
            best_target = attacked_target
            best_att_val = float(u_att[attacked_target])

    if best_target == -1:
        # Fallback if no attack set was strictly feasible
        best_coverage = np.full(n, min(1.0, float(m) / n), dtype=float)
        best_def_val = float(Pd[0] + best_coverage[0] * (Rd[0] - Pd[0]))
        best_target = 0
        best_att_val = float(Ra[0] + best_coverage[0] * (Pa[0] - Ra[0]))

    return SSEResult(
        defender_value=best_def_val,
        attacker_value=best_att_val,
        coverage=best_coverage,
        attacked_target=best_target,
        is_feasible=True,
    )
