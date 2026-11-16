# Phase 6 Walkthrough: Experiments, Statistical Testing, and Empirical Results

**Date:** 2026-10-20  
**Phase Status:** Historical results; reruns required after split, evaluator, and E6 wiring corrections  
**Package:** `asg.eval`  

---

## 1. Executive Summary

This walkthrough records historical runs only. Detector-dependent and simulation-derived results predate the corrected data split and evaluator; E6 additionally dropped its Variant A argument. Treat the numerical findings below as historical artifacts, not current evidence. Rerun the affected experiments before drawing conclusions. The listed statistical procedures describe those old runs and do not validate their corrected-protocol results.

Key scientific findings:
1. **Bayesian Spatial Memory Superiority (E3):** The 2D spatial Bayesian belief filter achieved **$0.530$** fraction of animal value protected (95% CI: $[0.468, 0.592]$), significantly outperforming the legacy prototype exponential decay model ($0.419$, 95% CI: $[0.339, 0.491]$; paired Wilcoxon $p = 0.0448$, Cohen's $d = 0.45$).
2. **Noise Resilience (E5):** Under elevated sensor noise ($\sigma \ge 0.1$), binary reactive and legacy agentic planners suffer target dropout and collapse to $0.270$ protected value, whereas **B4 Ours (ASG)** maintains **$0.498$ to $0.502$** ($p = 0.0040$, Holm-corrected).
3. **Honest Negative / Null Results:**
   - Under zero noise ($\sigma=0.0$) against dispersed stochastic SUQR attackers, the reactive baseline (B2) outperformed Ours ($0.533$ vs $0.327$).
   - E6 is invalidated: the Variant A flag was dropped by the runner, and the data split and simulator semantics have since changed. The historical E6 numbers support no ablation conclusion and require a rerun.
4. **Micro-Latency Breakdown (E8):** End-to-end processing executes in **$75.22$ ms** (**13.3 FPS**) on a single CPU core, with YOLO thermal perception accounting for 61.3% of latency and ORIGAMI game solving accounting for 36.9%.

---

## 2. Experimental Deliverables & Code Modules

### 2.1 Statistical Testing Engine (`src/asg/eval/stats.py`)
- `compute_bootstrap_ci`: Non-parametric percentile bootstrap confidence intervals (2,000 resamples).
- `paired_wilcoxon_test`: Exact paired non-parametric signed-rank hypothesis test.
- `holm_bonferroni_correction`: Family-Wise Error Rate (FWER) control across multiple baseline comparisons.
- `compute_effect_size`: Standardized Cohen's $d$ and rank-based Cliff's $\delta$.
- Unit tests: `tests/unit/test_stats.py` (4/4 passed).

### 2.2 Unified Experiment Runner (`src/asg/eval/run_experiments.py`)
Executes all experimental suites with recorded seeds:
- `run_experiment_e3()`: Memory ablation over 20 random seeds.
- `run_experiment_e5()`: Main factorial benchmark (6 planners $\times$ 6 noise levels $\times$ 2 attacker models $\times$ 20 seeds = 1,440 episodes).
- `run_experiment_e6()`: Component factorial ablation ({raw, calibrated} $\times$ {none, legacy, bayes} $\times$ payoff variants).
- `run_experiment_e7()`: Robustness across budgets $m \in \{1, 2, 4\}$ and grids $5\times5$ to $15\times15$.
- `run_experiment_e8()`: Micro-latency stage profiling.

### 2.3 Publication Tables & Figures (`tables.py`, `plots.py`)
- Auto-generates Markdown tables in `results/E1/` through `results/E8/`.
- Auto-generates 300 DPI publication PNG and vector PDF figures with Okabe-Ito colorblind-safe palettes and bootstrap confidence bands.
- Full findings synthesized in `docs/results_summary.md`.

---

## 3. Empirical Results Matrix & Artifact Paths

| Experiment | Description | Primary Metric | Best Method Result | Legacy Baseline | Statistical Significance | Artifact Paths |
|---|---|---|---|---|---|---|
| **E1** | Detector Benchmark | mAP@0.5 | **0.5105** | Naive split leaked | Zero leakage verified | `results/E1/` |
| **E2** | Historical calibration comparison | ECE-15 | Raw 0.0389; deployed Platt 0.1462; isotonic 0.0251 (not deployed) | Old split | Reevaluation required | `results/E2/` |
| **E3** | Belief Ablation | Protected Value | **0.530** (Bayes) | 0.419 (Legacy) | $p = 0.0448$, $d=0.45$ | `results/E3/` |
| **E4** | Solver Scaling | Runtime (100 targets) | **28.45 ms** (ORIGAMI) | 462.80 ms (LP) | **16.3x speedup** | `results/E4/` |
| **E5** | Main Benchmark ($\sigma=0.1$, Rational) | Protected Value | **0.498** (Ours) | 0.270 (Legacy) | **$p = 0.0040$** | `results/E5/` |
| **E6** | Component Ablation | Historical result invalidated; corrected code, split, and simulator need rerun | N/A | N/A | No supported conclusion | `results/E6/` |
| **E7** | Budget Scaling ($m=2.0$) | Protection Gain | **0.3809** (Ours) | 0.2264 (Uniform) | **+68.2% relative gain** | `results/E7/` |
| **E8** | Micro-Latency Profiling | Latency / FPS | **75.22 ms** / **13.3 FPS** | Unmeasured | 61.3% YOLO / 36.9% ORIGAMI | `results/E8/` |

---

## 4. Quality Gate & Standards Compliance

- **Ruff Linter:** 0 errors (`ruff check src/ tests/`)
- **Ruff Formatter:** All 55 files compliant with 88-char standard (`ruff format --check src/ tests/`)
- **Mypy Type Checking:** Strict mode clean on all 31 source files across `game/`, `belief/`, `sim/`, `eval/` (`mypy --strict`)
- **Pytest:** 40/40 passed in 13.5 s
- **Data Leakage Check:** 0 sequence, frame, or hash overlap across splits
- **Legacy Integrity:** Byte-identical SHA-256 verification on all 12 files in `legacy/`.
