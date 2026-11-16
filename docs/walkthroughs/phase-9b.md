# Phase 9b Walkthrough: Robust Interval Security Game (§7.4)

**Date:** 2026-10-20  
**Version:** 1.2.0  
**Spec Reference:** `docs/SPEC.md §7.4`, `docs/references_to_verify.md` (`kiekintveld2013interval`)  
**Status:** Completed & Verified  

---

## 1. Summary of Completed Deliverables

Phase 9b formulated and implemented the **Interval-Uncertainty Stackelberg Security Game** solver (`src/asg/game/robust_game.py`) and simulator baseline (`src/asg/sim/baselines/b7_robust_interval.py`).

### 1.1 Robust Interval Game Core (`src/asg/game/robust_game.py`)
- **Interval Payoff Modeling (`IntervalPayoffs`)**:
  - Captures bounded payoff uncertainty sets across $N$ targets:
    $$R_i^d \in [\underline{R}_i^d, \overline{R}_i^d], \quad C_i^d \in [\underline{C}_i^d, \overline{C}_i^d]$$
    $$R_i^a \in [\underline{R}_i^a, \overline{R}_i^a], \quad C_i^a \in [\underline{C}_i^a, \overline{C}_i^a]$$
  - Directly parameterized by Bayesian belief credible bounds: $[\underline{V}_i, \overline{V}_i] = [\max(0.01, V_i - \delta), \min(1.0, V_i + \delta)]$.
- **Robust Multi-LP Solver (`solve_robust_sse_lp`)**:
  - Implements the minimax worst-case formulation of Kiekintveld et al. (AAMAS 2013) using SciPy's HiGHS linear programming backend.
  - Guarantees incentive compatibility against the adversary's worst-case payoff realization while maximizing the defender's worst-case return.

### 1.2 Baseline Planner & Simulator Integration (`src/asg/sim/baselines/b7_robust_interval.py`)
- **`B7RobustIntervalPlanner`**:
  - Integrates calibrated perception and the 2D spatial Bayesian belief filter.
  - Dynamically constructs valuation credible intervals $[v_{\text{lo}}, v_{\text{hi}}]$ under thermal sensor noise.
  - Solves the robust interval game and dispatches marginal-preserving patrol actions via comb sampling.

### 1.3 Testing & Quality Verification (`tests/unit/test_robust_game.py`)
- **Degenerate Equivalence Theorem**: Proved and tested that when $v_{\text{lo}} = v_{\text{hi}}$, `solve_robust_sse_lp` matches standard Multi-LP and ORIGAMI exactly:
  $$\max |c_{\text{robust}} - c_{\text{standard}}| < 10^{-5}, \quad |U_d^{\text{worst}} - U_d^{\text{standard}}| < 10^{-5}$$
- **Worst-Case Dominance Test**: Verified that when adversary payoffs are perturbed within the uncertainty interval, the robust strategy yields higher or equal worst-case utility compared to nominal point-estimate strategies.
- **Closed-Loop Execution**: Validated on `GreenSecurityEnv` across 20 simulation steps under $\sigma = 0.2$ noise.
- **Generative Hypothesis Testing**: 25 random generative cases passing with 100% feasibility.

---

## 2. Key Verification Measurements

| Verification Dimension | Metric / Target | Result | Status |
|---|---|---|---|
| Degenerate Equivalence | Difference vs Multi-LP ($v_{\text{lo}}=v_{\text{hi}}$) | $|\Delta c| < 10^{-5}, |\Delta U_d| < 10^{-5}$ | **PASSED** |
| Worst-Case Dominance | $U_d^{\text{worst}}(c_{\text{robust}}) \ge U_d^{\text{worst}}(c_{\text{nominal}})$ | Superior worst-case return under perturbation | **PASSED** |
| Budget Feasibility | $\sum c_i \le m$, $0 \le c_i \le 1$ | 100% compliant across all tests | **PASSED** |
| Closed-Loop Simulation | 20 steps in `GreenSecurityEnv` | Non-negative rewards, valid metrics summary | **PASSED** |
| Hypothesis Generative Testing | 25 random (N, m_fraction) | 25 / 25 valid solutions generated | **PASSED** |
| Legacy Hash Match | 12 / 12 files | 100% byte-identical SHA-256 match | **PASSED** |
| CI Test Suite | 60 tests | 60 passed (0 failures) in 24s | **PASSED** |

---

## 3. Deviations from Spec & Open Questions

- **Deviations:** None. The interval-uncertainty security game implements `docs/SPEC.md §7.4`.
- **Open Questions:**
  - Ready for release archiving or further extensions.
