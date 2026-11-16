import numpy as np
import pulp

GRID_SIZE = 5
NUM_ZONES = GRID_SIZE * GRID_SIZE

def solve_baseline_game(risk_vector):
    """
    Solves a baseline Strong Stackelberg Equilibrium (SSE) for ranger patrol allocation.
    """
    prob = pulp.LpProblem("Ranger_Patrol_Optimization", pulp.LpMaximize)

    # Decision variables: Ranger patrol allocation x_i for each zone (sums to 1.0)
    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1) for i in range(NUM_ZONES)]

    # Auxiliary variable for defender expected utility
    U = pulp.LpVariable("Defender_Utility")

    # Objective: Maximize expected defender utility
    prob += U

    # Constraint: Total patrol allocation across all cells must sum to 1.0
    prob += pulp.lpSum(x) == 1.0

    # Payoff constraints for each zone based on risk
    for i in range(NUM_ZONES):
        prob += U <= x[i] * (1.0 - risk_vector[i]) - (1.0 - x[i]) * risk_vector[i]

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    strategy = np.array([pulp.value(x[i]) for i in range(NUM_ZONES)]).reshape((GRID_SIZE, GRID_SIZE))
    return strategy

if __name__ == '__main__':
    # Initial uniform baseline risk across all 25 zones
    initial_risk = np.full(NUM_ZONES, 0.2)
    
    print("--- PHASE 3: STACKELBERG GAME SOLVER BASELINE ---")
    patrol_allocation = solve_baseline_game(initial_risk)
    print("Optimal Ranger Patrol Distribution (5x5 Grid Probabilities):\n")
    print(np.round(patrol_allocation, 3))