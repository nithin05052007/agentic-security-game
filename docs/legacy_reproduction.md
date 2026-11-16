# Legacy Prototype Reproduction & Audit Report

**Date:** 2026-10-20  
**Status:** Completed (Phase 0 Audit)  
**Reference File:** `docs/reference/legacy_handoff.md`  
**Execution Environment:** Windows 11, Python 3.10.11, PyTorch 2.14.1+cpu, Ultralytics 8.4.171, PuLP 3.3.2.

---

## 1. Summary of Reproduction Results

| Claim ID | Legacy Claim Description | Verdict | Evidence / Log File | Root Cause / Technical Analysis |
|---|---|---|---|---|
| **C1** | Target cell allocation 20.9%, other cells 3.3% | **REPRODUCED** | `results/legacy_reproduction/temporal_sim.log` (t=1)<br>`tests/unit/test_legacy_characterization.py::test_legacy_target_cell_allocation_pin` | Solving $\max U \text{ s.t. } U \le x_i - R_i, \sum x_i = 1$ when one cell has $R_{target} = 0.2186$ (from prior $0.05 \times 0.85$ + detection $0.1761$) and 24 cells have $R = 0.0425$ yields $x_{target} = 0.209$ and $x_{other} = 0.033$. |
| **C2** | $U_D \ge 0.73$ at noise $\sigma = 0.50$ vs $0.44$ ("GUARDSS") and $0.55$ ("PAWS") | **NOT REPRODUCED (HARDCODED)** | `results/legacy_reproduction/benchmark.log`<br>`legacy/benchmark.py#L8-L10` | The numbers were hardcoded arrays in `legacy/benchmark.py`. No image corruption, no noise sampling, and no game evaluation took place. |
| **C3** | Temporal decay $\gamma = 0.85$ is "optimal" | **NOT REPRODUCED (UNSUPPORTED)** | `results/legacy_reproduction/ablation_study.log`<br>`legacy/ablation_study.py#L11` | The script merely plotted theoretical decay curves $1.0 \times \gamma^{t-1}$ across 10 steps. No utility, animal value, or interception metrics were computed. |
| **C4** | Strong Stackelberg Equilibrium (SSE) LP | **NOT REPRODUCED (MATHEMATICAL GAP)** | `legacy/game_solver.py#L26-L28` | The LP maximizes $U \le x_i - R_i$. There are no attacker payoffs, no attacker incentive constraints ($U_a(j) \ge U_a(i)$), and no follower best-response formulation. It is an ad-hoc maximin heuristic. |
| **C5** | Class threat weights & uncertainty discount $R_{hat} = R(1 - 0.5\sigma)$ | **REPRODUCED** | `results/legacy_reproduction/advanced_game_solver.log` | Function `solve_uncertainty_game` properly scales $R_i \cdot (1 - 0.5(1 - \max C))$. However, treating animals as poacher threats is a conceptual flaw. |

---

## 2. Detailed Findings

### 2.1 Allocation Reproduction (Claim C1)
When running `temporal_sim.py`, at time-step $t=1$, the validation image `0000000010_0000000000_0000000012_jpg...` contains an elephant detection with confidence $0.1761$.
- Prior risk for all 25 cells starts at $0.05$.
- Decay $\gamma = 0.85$ scales prior to $0.05 \times 0.85 = 0.0425$.
- Detection in target cell adds $0.1761 \implies R_{target} = 0.0425 + 0.1761 = 0.2186$.
- LP solution:
  $$\sum_{j} R_j = 0.2186 + 24 \times 0.0425 = 1.2386$$
  $$U = \frac{1 - 1.2386}{25} = -0.009544$$
  $$x_{target} = U + R_{target} = -0.009544 + 0.2186 = 0.209056 \approx 20.9\%$$
  $$x_{other} = U + R_{other} = -0.009544 + 0.0425 = 0.032956 \approx 3.3\%$$
This mathematically and empirically pins the reported legacy allocation.

### 2.2 Benchmark Figures (Claim C2)
Inspection of `legacy/benchmark.py` reveals lines 8–10:
```python
agentic_yolo26_utility = [0.88, 0.85, 0.82, 0.79, 0.76, 0.73]
binary_guardss_utility = [0.72, 0.68, 0.63, 0.58, 0.51, 0.44]
static_paws_utility    = [0.55, 0.55, 0.55, 0.55, 0.55, 0.55]
```
These arrays are purely synthetic and static. Phase 5 and Phase 6 must construct a true closed-loop simulation with noise-conditioned detector emulation and 20+ random seeds to measure genuine performance.

### 2.3 Gamma Optimality (Claim C3)
`legacy/ablation_study.py` plots $R(t) = \gamma^{t-1}$ for $\gamma \in [0.50, 0.70, 0.85, 0.95]$. No simulation of game outcomes or poaching dynamics was conducted. Claiming $\gamma = 0.85$ is optimal is ungrounded in empirical data. Experiment E3 will conduct an outcome-based sweep over $\gamma, \kappa, \lambda, \tau$.

---

## 3. Characterization Tests
Characterization tests locking in the legacy solver, temporal decay, and uncertainty adjustments have been authored in `tests/unit/test_legacy_characterization.py`:
- `test_legacy_uniform_allocation`: PASS
- `test_legacy_target_cell_allocation_pin`: PASS
- `test_legacy_temporal_decay_pin`: PASS
- `test_legacy_uncertainty_game_pin`: PASS

These tests guarantee that the legacy behavior is permanently frozen as a baseline comparator.
