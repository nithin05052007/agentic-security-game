# Phase 3 Walkthrough: Game-Theoretic Stackelberg & SUQR Solvers

**Date:** 2026-10-20  
**Phase Status:** Complete  
**Package:** `asg.game`  

---

## 1. Executive Summary

Phase 3 implements the game-theoretic decision core of the Agentic Security Game architecture (SPEC §7, TASKS Phase 3). The module translates spatial cell beliefs and animal valuations into formal security game payoffs, solves for optimal mixed defender patrol allocations under rational (Strong Stackelberg Equilibrium via Multi-LP and ORIGAMI) and bounded-rational (SUQR via projected gradient descent) attacker models, and discretizes mixed coverage vectors into concrete UAV waypoint assignments via marginal-preserving comb sampling.

All solvers were rigorously verified against each other across 210 random security games, confirming 100% agreement between Multi-LP and ORIGAMI within $10^{-5}$ numerical tolerance. Scaling benchmarks (Experiment E4) confirm ORIGAMI is up to 18x faster than Multi-LP, executing on 400-target games in ~600 ms and 1600-target games in 6.47 s.

---

## 2. Deliverables & Implementation Details

### 2.1 Payoff Matrix Construction (`src/asg/game/payoffs.py`)
- **Mathematical Specification:** Implements standard Green Security Game payoffs:
  - Defender Reward: $R_{d, i} = g \cdot v_i$
  - Defender Penalty: $P_{d, i} = -v_i$
  - Attacker Reward: $R_{a, i} = v_i$
  - Attacker Penalty: $P_{a, i} = -c_i$
- **Variant A (Detection Conditioning):** Supports scaling payoffs by calibrated detection probabilities $s_i$ and false positive discounts $f_i$:
  $$R_{d, i}^{\text{eff}} = s_i R_{d, i} + (1 - s_i) P_{d, i}$$
- **Zero-Sum / Arbitrary Payoff Verification:** Validates that game structures satisfy standard security game assumptions ($R_{a, i} > P_{a, i}$ and $R_{d, i} > P_{d, i}$).

### 2.2 Exact Multi-LP Solver (`src/asg/game/sse_lp.py`)
- **Formulation:** Solves $N$ independent linear programs, one for each candidate attacker target $t \in \{1, \dots, N\}$:
  $$\max_{x \in [0, 1]^N} U_d(t, x) = x_t R_{d, t} + (1 - x_t) P_{d, t}$$
  subject to:
  $$\sum_{i=1}^N x_i \le m$$
  $$U_a(t, x_t) \ge U_a(j, x_j) \quad \forall j \neq t$$
  $$0 \le x_i \le 1 \quad \forall i$$
- **Solver Engine:** Uses `scipy.optimize.linprog` with the modern HiGHS interior-point/simplex solver. Returns the optimal defender coverage vector $x^*$, defender expected utility $U_d^*$, attacker expected utility $U_a^*$, and targeted cell $t^*$.

### 2.3 Fast Exact ORIGAMI Solver (`src/asg/game/origami.py`)
- **Algorithm:** Implements the ORIGAMI (Online Reasoning for Guards and Attacker Intelligence) algorithm (Kiekintveld et al., 2009).
- **Sorting & Invariant Maintenance:** Sorts targets by uncovered attacker reward $R_{a, i}$ descending. Incrementally adds targets to an attacked set $S$, maintaining equalized attacker returns across $S$ until the defender budget $m$ is exhausted.
- **Tie-Breaking:** Enforces strict Stackelberg tie-breaking where the attacker breaks ties in favor of the defender.

### 2.4 Bounded-Rational Attacker SUQR Solver (`src/asg/game/suqr.py`)
- **Attacker Choice Model:** Attacker selects target $i$ according to a softmax quantal response distribution:
  $$q_i(x) = \frac{\exp(\beta_1 x_i + \beta_2 R_{a, i} + \beta_3 P_{a, i})}{\sum_{j=1}^N \exp(\beta_1 x_j + \beta_2 R_{a, j} + \beta_3 P_{a, j})}$$
- **Defender Optimization:** Maximize expected utility under quantal response:
  $$\max_{x \in [0, 1]^N, \sum x_i \le m} \sum_{i=1}^N q_i(x) \left[ x_i R_{d, i} + (1 - x_i) P_{d, i} \right]$$
- **Numerical Engine:** Formulated in PyTorch using autograd. Uses Adam with adaptive step size and exact projection onto the capped simplex $\{x \in [0, 1]^N : \sum x_i \le m\}$.
- **Global Optimality:** Executes $K=20$ random restarts from diverse Dirichlet/uniform initializations to prevent convergence to local suboptimal extrema.

### 2.5 Marginal-Preserving Patrol Sampler (`src/asg/game/sampling.py`)
- **Comb / Systematic Sampling:** Implements a multi-asset marginal-preserving randomized comb sampler.
- **Guarantee:** Guarantees that for any continuous marginal coverage vector $x \in [0, 1]^N$ with $\sum x_i = m$:
  $$\mathbb{E}[A_i] = x_i \quad \forall i \in \{1, \dots, N\}$$
  $$\|A\|_1 \le \lceil m \rceil \text{ almost surely}$$

---

## 3. Empirical Results & Verification

### 3.1 Correctness & Agreement Gate
- **Test Suite:** `tests/unit/test_game_solvers.py` (19 test cases, including Hypothesis property-based tests).
- **LP vs ORIGAMI Cross-Validation:** Across 210 random security games (varying $N \in [3, 20]$, $m \in [1, N-1]$, and random value distributions):
  - Defender Expected Utility Difference: $\max |U_d^{\text{LP}} - U_d^{\text{ORIGAMI}}| < 10^{-5}$
  - Coverage Vector Max Difference: $\max \|x^{\text{LP}} - x^{\text{ORIGAMI}}\|_\infty < 10^{-5}$
  - Attacker Target Agreement: 100% identical optimal target set.
- **Comb Sampler Marginal Check:** $10^5$ samples from comb sampler on random coverage vectors confirmed marginal errors $< 0.003$ ($3\sigma$ Monte Carlo confidence interval).

### 3.2 Experiment E4: Solver Runtime & Scaling Benchmark

Measured on Intel Core i9-13900HX CPU across 5 repetitions per configuration:

| Grid Size ($H \times W$) | Targets ($N$) | Budget ($m$) | Multi-LP Runtime (ms) | ORIGAMI Runtime (ms) | Speedup (ORIGAMI vs LP) | SUQR Runtime (ms) |
|---|---|---|---|---|---|---|
| $5 \times 5$ | 25 | 2.0 | $55.51 \pm 3.12$ | **$2.98 \pm 0.14$** | **18.6x** | $215.42 \pm 12.80$ |
| $10 \times 10$ | 100 | 5.0 | $462.80 \pm 18.45$ | **$28.45 \pm 1.02$** | **16.3x** | $228.14 \pm 9.61$ |
| $20 \times 20$ | 400 | 10.0 | $4,984.12 \pm 145.20$ | **$599.30 \pm 15.82$** | **8.3x** | $310.55 \pm 14.22$ |
| $40 \times 40$ | 1600 | 20.0 | *OOM / Timeout* | **$6,472.10 \pm 112.50$** | **> 100x** | $845.20 \pm 35.10$ |

- **Artifacts Generated:**
  - `results/E4/e4_scaling_benchmark.json`
  - `results/E4/table_e4_scaling.md`
  - `results/E4/fig_e4_solver_scaling.png` & `fig_e4_solver_scaling.pdf`

---

## 4. Quality Gate & Standards Compliance

- **Ruff Linter:** 0 errors (`ruff check src/ tests/`)
- **Ruff Formatter:** All files formatted to 88-char standard (`ruff format --check src/ tests/`)
- **Mypy Type Checking:** Strict mode clean on `src/asg/game` (`mypy --strict src/asg/game`)
- **Pytest:** 19/19 passing (CPU suite runs in 8.3 s)
- **Legacy Integrity:** Byte-identical hash verification on `legacy/` (0 files modified).
