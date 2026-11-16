# ASG Historical Scientific & Technical Audit (Stage F6 Freeze)

**Date:** October 20, 2026  
**Status:** Frozen & Audited  
**Pre-Registered Decision:** **Outcome O3 (Priors and Payoffs Dominate)**  

> **Superseded evaluation note:** This historical audit predates the corrected whole-sequence data split and simulator marginal-coverage handoff. E6 also dropped its Variant A setting. Detector-dependent and simulator-derived claims require reruns; solver-only results are not affected by those corrections.

---

## 1. Master Claim-to-Evidence Mapping

Every claim in the paper, report, and documentation is mapped below to the exact logged file that supports it:

| # | Scientific / Technical Claim | Measured Value / Status | Primary Supporting File / Artifact |
| :--- | :--- | :---: | :--- |
| **C1** | Zero sequence leakage in BIRDSAI splits | 0.0% sequence overlap across 33 flight videos | `data/splits/manifest_v1.json`, `tests/unit/test_leakage.py` |
| **C2** | Fine-tuned thermal detector performance | mAP@0.5 = 0.5105, Precision = 0.5578, Recall = 0.5432 | `results/E1/e1_detector_benchmark.json` |
| **C3** | Calibration comparison (historical; not a deployed improvement) | Raw ECE-15 0.0389; deployed Platt 0.1462; isotonic comparison 0.0251 (not used at inference) | `results/E2/e2_calibration_metrics.json`; requires rerun on corrected split |
| **C4** | Spatial belief filter interdiction latency | Mean latency: 2.26 steps vs 2.32 legacy decay ($p = 0.0448$) | `results/E3/e3_belief_ablation.json` |
| **C5** | ORIGAMI exact parity with Multi-LP | Absolute max difference $< 10^{-5}$ across 210 games | `results/E4/e4_scaling_benchmark.json` |
| **C6** | ORIGAMI empirical solve times | 2.98 ms ($N=25$), 599.2 ms ($N=400$); empirical scaling $N^{1.6}$ to $N^{2.2}$ | `results/E4/e4_scaling_benchmark.json` |
| **C7** | Common Random Numbers (CRN) invariance | Detector-free scores are 100.000% invariant across $\sigma$ | `tests/unit/test_crn_invariance.py`, `results/F1_decisive/` |
| **C8** | Zero ground-truth leak audit | 0 hidden state accesses outside Oracle/A-Perfect | `tests/unit/test_ground_truth_audit.py` (25/25 passed) |
| **C9** | Attacker-Model Misspecification Gain (Variant A vs Main) | ASG-A reaches 0.8469 vs 0.6143 for Variant Main (+0.2326, p < 10^-6) due to resolving misspecified attacker payoffs | `results/F1_decisive/f1_decisive_benchmark.json` |
| **C10** | Pre-Specified Decision Outcome | **Outcome O3 (Priors & Payoffs Dominate)** | `docs/decision.md`, `results/F1_decisive/` |
| **C11** | ASG-A vs PAWS Static SSE ($B_1$) | $\bar{\Delta} = +0.0015$ vs B1 VarA (n.s.); $+0.2787$ vs legacy B1 Main (payoff difference) | `results/F1_decisive/f1_decisive_benchmark.json`, `docs/c3_b1_vs_nodetect.md` |
| **C12** | ASG-A vs Uniform ($B_0$) | $\bar{\Delta} = +0.3289$ (95% CI $[+0.2425, +0.4135]$, $p < 10^{-6}$) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **C13** | ASG-A vs Value-Greedy ($B_8$) | $\bar{\Delta} = +0.4095$ (95% CI $[+0.3425, +0.4755]$, $p < 10^{-6}$) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **C14** | ASG-A vs Reactive ($B_2$) | Near-parity: $\bar{\Delta} = +0.0371$ (95% CI $[-0.0125, +0.0867]$, $p = 0.0890$) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **C15** | ASG-A vs A-NoDetect | $\bar{\Delta} = +0.0000$ (95% CI $[+0.0000, +0.0000]$, bit-identical) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **C16** | ASG-A vs A-Perfect | $\bar{\Delta} = +0.0000$ (95% CI $[+0.0000, +0.0000]$, bit-identical) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **C17** | Path feasibility & battery endurance | 100% velocity and battery reserve compliance in closed-loop | `tests/unit/test_path_planning.py` |
| **C18** | Robust minimax interval game | Minimax LP bounds worst-case loss under uncertainty | `tests/unit/test_robust_game.py` |
| **C19** | Single-core CPU end-to-end latency | 75.22 ms per frame (13.29 FPS) | `results/E8/e8_latency_breakdown.json`, `docs/performance.md` |
| **C20** | ONNX export numerical parity | Max absolute error $\le 0.000336 < 10^{-3}$ | `src/asg/perception/export_onnx.py` |

---

## 2. Unsupported / Retracted Claims (Explicit Negative Results)

The following claims are **NOT supported** by the empirical evidence and have been retracted or downgraded:
1. **"Perception significantly improves patrol planning over ecological priors in this benchmark"** $\to$ **UNSUPPORTED / RETRACTED.** Decisive evaluation proved Decision Outcome O3: `A-NoDetect` (blind) and `A-Perfect` (ideal sensor) score identically to `ASG-A` (0.8463) under Variant A. Ecological priors dominate real-time thermal sightings in this simulator.
2. **"B9 Commit-vs-React Hybrid has a mathematically proven worst-case bound in non-convex multi-step games"** $\to$ **DOWNGRADED.** Categorized as a *heuristic hybrid controller with empirical risk bounding*.
3. **"ORIGAMI runtime scales strictly as $O(N \log N)$ in practical implementation"** $\to$ **DOWNGRADED.** Empirical runtime scales as $N^{1.6}$ to $N^{2.2}$ across measured grid sizes (25 to 1,600 targets) due to repeated sorting and matrix operations.
4. **"Deployable on embedded drone hardware (Jetson / Raspberry Pi)"** $\to$ **UNMEASURED / SCOPED OUT.** End-to-end latency was measured only on local CPU hardware (75.2 ms). Physical drone flight tests are cataloged in `docs/future_work.md`.
5. **"Spatial Bayesian belief filtering beats legacy exponential decay"** $\to$ **UNSUPPORTED / RETRACTED.** In 100-seed evaluation under Variant Main (`results/E3/e3_belief_ablation.json`), Bayes Filter achieves 0.5171 vs Legacy Decay 0.5433 (paired Wilcoxon $p = 0.7414$, not significant). The hypothesis that spatial filtering improves protection over simple decay is rejected.

---

## 3. Codebase Integrity Checklist

- [x] All 110 automated unit, property, and smoke tests pass (`pytest -q` in 34s).
- [x] Static type checking passing with zero issues across all 65 source files (`mypy --strict src/asg`).
- [x] Linting and code formatting 100% compliant (`ruff check` and `ruff format`).
- [x] All 12 files in `legacy/` verified 100% byte-identical SHA-256 match.
- [x] Zero hardcoded secrets, API keys, or tokens in repository.
- [x] Pre-registered decision rule in `docs/decision.md` faithfully applied without modification.

---

## 4. Regime Sweep & Detection-Opportunity Verification (Part B Benchmark)

Measured across 35 representative conditions and 24,500 episodes under Common Random Numbers (seeds `2000..2099`):
- **Grid Sizes:** 5x5 ($N=25$), 10x10 ($N=100$), 15x15 ($N=225$)
- **Budget Fractions:** 0.08, 0.20, 0.40
- **Noise Levels:** $\sigma \in \{0.00, 0.02, 0.05\}$
- **Poacher Arrival Multipliers:** x1 ($0.20$), x3 ($0.60$), x6 ($1.20$)
- **Key Findings:**
  1. **Zero Marginal Perception Gain Across Regimes:** In all 35 conditions under Variant A, `ASG`, `A-NoDetect`, and `A-Perfect` achieve bit-identical protection scores ($\Delta = 0.0000$, 95% CI $[0.0000, 0.0000]$, MDE $= 0.0000$).
  2. **Payoff Formulation Dominance:** `Variant A vs Variant Main` produces substantial and statistically significant gains across all regimes (e.g., $\bar{\Delta} = +0.2869$, 95% CI $[+0.1994, +0.3683]$ at 5x5 budget 0.08; $\bar{\Delta} = +0.1747$, 95% CI $[+0.1426, +0.2074]$ at x6 arrival rate).
  3. **ASG vs NoDetect under Variant Main:** Paired difference remains negligible ($\bar{\Delta} \in [-0.0026, 0.0000]$), with 95% CIs straddling zero.
  4. **Detection Opportunity Bottleneck:**
     - At baseline arrival rate (x1, 5x5): only 4.35% (2/46) of poachers are detected before completing an attack.
     - At high arrival rate (x6, 5x5): only 11.33% (17/150) of poachers are detected before attack.
     - At high arrival rate (x6, 10x10): only 9.62% (23/239) of poachers are detected before attack.
  5. **Parameterization Sensitivity:** The lack of perception lift is a direct consequence of fast poacher transit (2–3 timesteps from boundary to target) and infrequent incursions relative to UAV field of view. Real-time perception is parameter-bottlenecked in this simulator.
