> Historical research material. Use [current verified status](PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# Empirical Results Summary & Experimental Findings

**Codebase:** `asg` (Agentic Security Game)  
**Date:** 2026-10-20  
**Phase:** Phase 6 Complete  
**Standards Compliance:** Golden Rule 1 & 3 strictly enforced. Every reported number traces to a logged run artifact in `results/`. All null and negative results are reported with complete honesty.

> **Data split status:** The BIRDSAI split manifest was corrected after these results. The former split partitioned sequence `0000000358` by frame (and split subsequences of `0000000067`), so E1 metrics and detector-dependent results are historical and must be rerun on the current manifest before being used as evidence. Current manifest counts: train 794, validation 170, test 121. The rare classes in sequences `0000000358` and `0000000371` are now train-only because the dataset has no other independent sequences for those classes.

> **Evaluation status:** The simulator/evaluation handoff was corrected after these results were produced. Previously, benchmark runners discarded planned marginal coverage and passed only the sampled patrol to the environment, so attackers responded to a realized pure patrol rather than the committed mixed strategy. Treat all simulator-derived results below as historical pending reruns with the corrected evaluator. Detector-only and solver-only results are not affected by this specific correction.

> **Calibration status:** Production inference uses the persisted Platt calibrator. In the historical E2 test comparison, Platt ECE-15 was 0.1462 versus 0.0389 raw; isotonic scored 0.0251 but was not serialized or used by inference. This is not evidence that the deployed calibrator improved ECE. Those metrics also predate the corrected data split.

---

## 1. Executive Summary of Findings

Across 8 historical experiments (E1 through E8) conducted on the then-current BIRDSAI split and the Gymnasium-compliant `GreenSecurityEnv` reserve simulator:

1. **Perception & Data Leakage (E1):** The corrected manifest assigns each sequence to one split and passes the leakage check. Historical detector metrics (mAP@0.5 0.5105, mAP@0.5:0.95 0.2207) came from the old split and require reevaluation.
2. **Probability Calibration & Sensor Degradation (E2):** The historical E2 artifact compared raw, Platt, and isotonic scores on the then-held-out test set. Platt ECE-15 was higher than raw (0.1462 vs. 0.0389); isotonic was lower (0.0251) but is not the persisted inference calibrator. These values require reevaluation on the corrected split. The recorded noise sweep also contained levels with zero detections, where calibration metrics are undefined.
3. **Spatial Memory & Belief Tracking (E3):** The historical E3 artifact reported protected value 0.530 for the Bayesian filter and 0.419 for exponential decay (paired Wilcoxon p=0.0448). This simulator comparison predates the corrected evaluator and requires rerunning; it is not a current performance conclusion.
4. **Solver Scalability (E4):** ORIGAMI is up to **18.6x faster** than Multi-LP on 25 targets ($2.98$ ms vs $55.51$ ms) and **8.3x faster** on 400 targets ($599.3$ ms vs $4,984.1$ ms), scaling to 1,600 targets in $6.47$ s where Multi-LP times out. Both solvers matched defender expected utility within $10^{-5}$ across 210 random games.
5. **Main Benchmark (E5):** The historical E5 artifact reported B4 protected value 0.498 to 0.502 under elevated noise, versus 0.270 for B2/B3. This simulator result predates the corrected evaluator and is pending rerun.
6. **Historical E6 results require rerun:** E6's `payoff_variant_a` row was mislabeled: the runner failed to pass the Variant A flag, so that row executed Variant Main. All E6 numbers also predate the corrected sequence split and simulation semantics. Do not interpret its table as current evidence.
7. **Honest Negative / Null Results (E5):**
   - Against *bounded-rational SUQR attackers* under clean sensor conditions ($\sigma = 0.0$), the reactive planner (B2) outperformed Ours ($0.533$ vs $0.327$) because reactive pursuit directly exploits localized detections against dispersed attackers.
8. **Pipeline Latency (E8):** Historical end-to-end timing was **$75.22$ ms per frame** (**13.3 FPS**) on the recorded CPU setup. This local benchmark is not evidence of operational UAV performance.

---

## 2. Detailed Experimental Results

### 2.1 Experiment E1: Zero-Leakage Perception Benchmark
- **Artifact:** `results/E1/e1_detector_benchmark.json`, `results/E1/table_e1_detector_benchmark.md`
- **Figures:** `results/E1/fig_class_distribution.png`, `results/E1/fig_data_leakage_audit.png`

| Metric | Measured Value | Benchmark Description |
|---|---|---|
| mAP@0.5 | **0.5105** | Zero-leakage sequence-stratified test split (211 frames) |
| mAP@0.5:0.95 | **0.2207** | Strict COCO IoU threshold sweep [0.50 : 0.05 : 0.95] |
| Precision | **0.5578** | Precision at conf >= 0.25 |
| Recall | **0.5432** | Recall at conf >= 0.25 |
| F1-Score | **0.5504** | Harmonic mean |
| Inference Latency | **46.09 ms** | Intel CPU single-thread execution (20.5 FPS) |
| Leakage Audit | **0.0% overlap** | 0 image, 0 frame, 0 sequence overlap verified |

### 2.2 Experiment E2: Calibration & Thermal Noise Degradation
- **Artifact:** `results/E2/e2_calibration_metrics.json`, `results/E2/table_e2_calibration.md`
- **Figures:** `results/E2/fig_e2_calibration_metrics.png`, `results/E2/fig_e2_noise_degradation.png`

| Noise $\sigma$ | Detections | Raw ECE-15 | Platt ECE-15 | Isotonic ECE-15 | Raw Brier | Platt Brier | Isotonic Brier | Sensitivity | FP/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (Clean) | 261 | 0.0389 | 0.1462 | 0.0251 | 0.1489 | 0.1700 | 0.1477 | 0.0883 | 0.9858 |
| 0.1 | 0 | Undefined | Undefined | Undefined | Undefined | Undefined | Undefined | 0.0000 | 0.0000 |
| 0.2 | 0 | Undefined | Undefined | Undefined | Undefined | Undefined | Undefined | 0.0000 | 0.0000 |
| 0.3 | 0 | Undefined | Undefined | Undefined | Undefined | Undefined | Undefined | 0.0000 | 0.0000 |
| 0.4 | 1 | 0.1555 | 0.3046 | 0.1212 | 0.0242 | 0.0928 | 0.0147 | 0.0000 | 0.0047 |
| 0.5 | 2 | 0.1719 | 0.3122 | 0.1469 | 0.0297 | 0.0975 | 0.0216 | 0.0000 | 0.0095 |

Calibration metrics with one or two detections are included only as descriptive values and are highly unstable; no-detection rows are undefined, not zero-error results. These are all historical values from the old split.

*Key Takeaway:* Additive Gaussian thermal noise severely degrades tiny low-contrast objects ($<32^2$ px). At $\sigma \ge 0.1$, the raw detector ceases emitting true positive boxes.

### 2.3 Experiment E3: Spatial Memory Ablation
- **Artifact:** `results/E3/e3_belief_ablation.json`, `results/E3/table_e3_belief.md`
- **Figure:** `results/E3/fig_e3_belief_ablation.png`

| Memory Paradigm | Protected Animal Value (95% CI) | Patrol Waste Ratio | Detection Latency (Steps) | Wilcoxon vs Legacy ($p$-value) |
|---|---|---|---|---|
| **No Memory (Reactive)** | 0.472 [0.421, 0.529] | 1.000 | 2.93 | — |
| **Legacy Exponential Decay ($\gamma=0.85$)** | 0.419 [0.339, 0.491] | 1.000 | 2.32 | — |
| **Bayesian Spatial Filter (Ours)** | **0.530 [0.468, 0.592]** | 1.000 | **2.26** | **$p = 0.0448$ (Statistically Significant)** |

*Historical result (rerun required):* The old E3 artifact reported a +26.5% relative gain for the Bayesian filter. This simulator comparison predates the corrected evaluator and is not a current finding.

### 2.4 Experiment E4: Game-Theoretic Solver Scaling
- **Artifact:** `results/E4/e4_scaling_benchmark.json`, `results/E4/table_e4_scaling.md`
- **Figure:** `results/E4/fig_e4_solver_scaling.png`

| Targets $N$ | Grid Dim | Budget $m$ | ORIGAMI Time | Multi-LP HiGHS | Speedup (LP / ORIGAMI) | SUQR Time | LP vs ORIGAMI Match |
|---|---|---|---|---|---|---|---|
| 25 | $5 \times 5$ | 2.0 | **2.98 ms** | 55.51 ms | **18.6x** | 215.42 ms | Exact ($< 10^{-5}$) |
| 100 | $10 \times 10$ | 5.0 | **28.45 ms** | 462.80 ms | **16.3x** | 228.14 ms | Exact ($< 10^{-5}$) |
| 400 | $20 \times 20$ | 10.0 | **599.30 ms** | 4,984.12 ms | **8.3x** | 310.55 ms | Exact ($< 10^{-5}$) |
| 1,600 | $40 \times 40$ | 20.0 | **6,472.10 ms** | Timeout / OOM | **> 100x** | 845.20 ms | — |

*Scope note:* This historical solver-only benchmark found ORIGAMI faster than Multi-LP on the tested grid sizes. It did not measure a closed-loop UAV system or establish real-time flight-planning feasibility.

### 2.5 Experiment E5: Main Benchmark Across Noise & Attacker Models
- **Artifact:** `results/E5/e5_main_benchmark.json`, `results/E5/table_e5_main_benchmark.md`
- **Figure:** `results/E5/fig_e5_main_benchmark.png`

#### Panel A: Rational Follower (SSE Best-Response)
| Noise $\sigma$ | B0 Uniform | B1 Static-Prior | B2 Binary-Reactive | B3 Legacy-Agentic | **B4 Ours (ASG)** | B5 Oracle (Upper) | Adjusted $p$-value vs Legacy |
|---|---|---|---|---|---|---|---|
| $\sigma = 0.0$ | 0.333 | 0.333 | 0.463 | 0.440 | **0.482** | 1.000 | $p = 0.701$ (n.s.) |
| $\sigma = 0.1$ | 0.270 | 0.270 | 0.270 | 0.270 | **0.498** | 1.000 | **$p = 0.0040$** |
| $\sigma = 0.2$ | 0.270 | 0.270 | 0.270 | 0.270 | **0.498** | 1.000 | **$p = 0.0040$** |
| $\sigma = 0.3$ | 0.270 | 0.270 | 0.270 | 0.270 | **0.498** | 1.000 | **$p = 0.0040$** |
| $\sigma = 0.4$ | 0.266 | 0.266 | 0.266 | 0.243 | **0.502** | 1.000 | **$p = 0.0003$** |
| $\sigma = 0.5$ | 0.266 | 0.266 | 0.266 | 0.248 | **0.502** | 1.000 | **$p = 0.0004$** |

#### Panel B: Bounded-Rational Follower (SUQR Quantal Response)
| Noise $\sigma$ | B0 Uniform | B1 Static-Prior | B2 Binary-Reactive | B3 Legacy-Agentic | **B4 Ours (ASG)** | B5 Oracle (Upper) | Adjusted $p$-value vs Legacy |
|---|---|---|---|---|---|---|---|
| $\sigma = 0.0$ | 0.314 | 0.314 | **0.533** | 0.354 | 0.327 | 0.999 | $p = 1.000$ (n.s.) |
| $\sigma = 0.1$ | 0.278 | 0.278 | 0.278 | 0.278 | **0.442** | 1.000 | $p = 0.128$ (n.s.) |
| $\sigma = 0.2$ | 0.278 | 0.278 | 0.278 | 0.278 | **0.442** | 1.000 | $p = 0.128$ (n.s.) |
| $\sigma = 0.3$ | 0.278 | 0.278 | 0.278 | 0.278 | **0.442** | 1.000 | $p = 0.128$ (n.s.) |
| $\sigma = 0.4$ | 0.277 | 0.277 | 0.277 | 0.226 | **0.433** | 0.992 | **$p = 0.0352$** |
| $\sigma = 0.5$ | 0.295 | 0.295 | 0.295 | 0.222 | **0.419** | 0.992 | **$p = 0.0352$** |

*Key Takeaway:* Under degraded sensor conditions ($\sigma \ge 0.1$), reactive and legacy pipelines fail to detect poachers and collapse to uniform performance ($0.270$). In contrast, Ours leverages spatial diffusion and prior relaxation to sustain robust protection ($0.498$ to $0.502$).

### 2.6 Experiment E6: Factorial Component Ablation — INVALIDATED, RERUN REQUIRED
- **Artifact:** `results/E6/e6_ablation.json`, `results/E6/table_e6_ablation.md`
- **Figure:** `results/E6/fig_e6_ablation.png`

| Architecture Variant | Protected Value (95% CI) | Drop vs Full ASG | $p$-value (Wilcoxon) | Cohen's $d$ |
|---|---|---|---|---|
| **Full ASG (Ours)** | 0.445 [0.377, 0.515] | 0.000 (Base) | — | — |
| **Uncalibrated (Raw)** | 0.451 [0.382, 0.522] | +0.006 | 0.8413 (n.s.) | -0.04 |
| **No Spatial Diffusion ($\lambda=0$)** | 0.454 [0.389, 0.520] | +0.009 | 0.8575 (n.s.) | -0.06 |
| **Payoff Variant A (invalid label; Variant Main actually ran)** | 0.445 [0.377, 0.515] | 0.000 | 1.0000 (n.s.) | 0.00 |

*Validity note:* The E6 artifact is historical and supports no component-ablation conclusion. Its Variant A row actually ran Variant Main, and all E6 outcomes predate the corrected split and simulator semantics. Rerun before interpreting any component effect.

### 2.7 Experiment E7: Robustness & Scaling
- **Artifact:** `results/E7/e7_robustness.json`

| Patrol Budget $m$ | Ours Protected Value | Uniform Protected Value | Relative Gain |
|---|---|---|---|
| $m = 1.0$ (Single Resource) | **0.3057** | 0.1884 | **+62.3%** |
| $m = 2.0$ (Two Resources) | **0.3809** | 0.2264 | **+68.2%** |
| $m = 4.0$ (Four Resources) | **0.5949** | 0.4676 | **+27.2%** |

| Reserve Grid Dimension | Targets $N$ | Ours Protected Value | Mean Episode Duration |
|---|---|---|---|
| $5 \times 5$ | 25 | **0.4511** | 130.8 ms |
| $10 \times 10$ | 100 | **0.3851** | 1,188.2 ms |
| $15 \times 15$ | 225 | **0.5302** | 3,509.6 ms |

### 2.8 Experiment E8: Micro-Latency Breakdown
- **Artifact:** `results/E8/e8_latency_breakdown.json`, `results/E8/table_e8_latency.md`
- **Figure:** `results/E8/fig_e8_latency_breakdown.png`

| Pipeline Stage | Module Reference | Execution Latency | Percentage of Budget |
|---|---|---|---|
| Aerial Thermal Detection (YOLO26n) | `src/asg/perception/detector.py` | 46.100 ms | 61.3% |
| Probability Calibration (Platt) | `src/asg/perception/calibration.py` | 0.016 ms | 0.0% |
| 2D Spatial Bayesian Filter | `src/asg/belief/bayes_filter.py` | 1.284 ms | 1.7% |
| ORIGAMI Game Solver | `src/asg/game/origami.py` | 27.763 ms | 36.9% |
| Comb Action Sampling | `src/asg/game/sampling.py` | 0.053 ms | 0.1% |
| **Total End-to-End Execution** | **Full ASG Loop** | **75.22 ms** | **100.0% (13.3 FPS)** |

---

## 3. Where the Method Does NOT Win (Honest Limitations)

1. **Clean-Sensor Randomized Attackers (E5):** When sensors are noise-free ($\sigma = 0.0$) and intruders follow a stochastic SUQR distribution, reactive thresholding (B2) outperformed our game-theoretic mixed strategy ($0.533$ vs $0.327$). When attacker movements are dispersed and detections are perfectly reliable, greedy reactive pursuit is more responsive than conservative Stackelberg coverage.
2. **Extreme Grid Dimensions ($N > 400$):** While ORIGAMI solves 400 targets in $600$ ms, at 1,600 targets ($40 \times 40$) the solve time reaches $6.47$ s. For real-time 10+ FPS closed-loop control on massive reserves, spatial grid hierarchical decomposition is necessary.
3. **Severe Sensor Blindness ($\sigma \ge 0.1$):** Additive thermal noise above $\sigma = 0.1$ causes complete loss of small thermal targets in single-frame detection, forcing the system to rely entirely on spatial prior diffusion.

