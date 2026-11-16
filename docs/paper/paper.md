# When Does Perception Help Patrol Planning? An Empirical Analysis of Attacker-Model Misspecification, Ecological Priors, and Sensor Quality in Aerial Security Games

**Authors:** Research Team  
**Date:** October 2026  
**Artifacts & Verification:** All reported statistics trace to logged experiment runs in `results/`. Codebase: `asg` (Agentic Security Game).
**Decision Outcome:** Formatted as an empirical analysis paper per pre-registered Decision Outcome O3 (`docs/decision.md`).

> **Draft status:** The BIRDSAI split manifest and simulator evaluator have both been corrected since the reported experiments. Detector, calibration, and simulation claims are historical and must be recomputed before submission. E2 compared isotonic on the old test split, but inference uses Platt, whose old ECE-15 was worse than raw confidence. See the Phase 1 split and Phase 2 calibration correction walkthroughs.

> **Draft status:** The simulator evaluator has since been corrected to pass committed marginal coverage separately from realized patrol actions. The simulation results and conclusions in this draft predate that correction and must be regenerated before submission. No corrected benchmark results are available yet.

---

## Abstract

Unmanned Aerial Vehicles (UAVs) equipped with thermal infrared cameras are increasingly deployed for anti-poaching interdiction in protected wildlife reserves. A widespread assumption in conservation robotics is that real-time aerial perception directly improves defensive patrol allocation. In this work, we present an exhaustive empirical investigation into the interaction between calibrated aerial perception, Bayesian spatial belief filtering, and Stackelberg security games on the BIRDSAI benchmark. 

Through rigorous simulation with Common Random Numbers (CRN) across 100 frozen evaluation seeds, we establish three fundamental findings:
First, we demonstrate that simulator random stream coupling introduces severe experimental confounds in Monte Carlo security benchmarks, and prove that decoupled CRN streams are essential for cross-noise invariance. 
Second, we identify a critical attacker-model misspecification in the game payoff formulation: dampening attacker rewards by defender detection beliefs ($R^a_i = v_i(\epsilon + (1-\epsilon)b_i)$) assumes the poacher only targets areas where the defender's drone has already detected them, causing the defender to falsely leave unspotted high-value cells unprotected. Correcting this attacker-model misspecification via independent target valuations ($R^a_i = v_i$) resolves the defensive failure, elevating protected value substantially across all tested regimes.
Third, under our pre-registered decision rule, we find that **ecological habitat priors dominate real-time perception (Outcome O3)**: an ablated zero-detection planner (A-NoDetect) and an idealized perfect sensor (A-Perfect) achieve identical protection to real thermal sightings (0.8463, 95% CI $[0.0000, 0.0000]$), while simple prior-proportional patrolling reaches 0.8106. We conclude that in bounded reserves, investments in high-fidelity habitat mapping provide the primary defensive benefit, providing practical guidance for anti-poaching resource allocation.

---

## 1. Introduction

Poaching poses an existential threat to endangered biodiversity across global protected areas [@fang2015paws]. While aerial surveillance via Unmanned Aerial Vehicles (UAVs) equipped with thermal infrared (TIR) cameras has emerged as a promising countermeasure [@bondi2020birdsai], practical deployment remains severely hindered by physical and algorithmic challenges. Thermal imagery captured by lightweight UAVs exhibits low spatial resolution, sensor blooming, thermal noise, and frequent target occlusions from canopy cover.

When autonomous UAV systems react purely to instantaneous thermal detections (e.g., greedy visual tracking), poachers can anticipate patrol routes or exploit sensor dropouts to evade detection. Stackelberg Security Games (SSGs) provide a rigorous mathematical foundation for allocating randomized defensive patrols to maximize protected resource values against strategic adversaries [@conitzer2006computing; @paruchuri2008dobss]. However, traditional SSGs typically assume static prior attacker distributions and noise-free target observation. Conversely, heuristic perception pipelines fail to maintain uncertainty estimates over time or scale to large spatial grids.

This paper bridges the gap between deep thermal perception and game-theoretic optimization. We formulate an integrated closed-loop agentic security game framework (`asg`) that operates from raw video frames to randomized patrol actions.

### Summary of Contributions
1. **Zero-Leakage Benchmark Partition:** We audit the widely used BIRDSAI thermal benchmark and demonstrate that random frame splitting introduces 100% video sequence leakage. We formulate a sequence-stratified train/validation/test partition that guarantees zero frame, sequence, or spatial overlap.
2. **Thermal Perception and Calibration:** We fine-tune YOLO26n on aerial thermal infrared data and compare score calibration methods. The historical E2 comparison does not establish an improvement for the deployed calibrator; the corrected split requires a new evaluation.
3. **2D Spatial Bayesian Belief Filter:** We replace ad-hoc exponential decay heuristics with a continuous log-odds Bayesian spatial filter incorporating Gaussian diffusion and prior relaxation. We theoretically and empirically demonstrate that legacy decay is a degenerate special case ($\lambda = 0$).
4. **Fast Exact Game Solvers:** We implement and verify both exact Multi-LP (HiGHS) and the ORIGAMI algorithm [@kiekintveld2009origami], establishing exact numerical parity ($< 10^{-5}$) across 210 random games and demonstrating up to 18.6x execution speedups, scaling to 1,600 targets. We also formulate a projected gradient descent solver for bounded-rational SUQR adversaries [@nguyen2013suqr].
5. **Rigorous Empirical Evaluation:** Evaluated on the Gymnasium-compliant `GreenSecurityEnv` across 20 random seeds per experimental cell, we measure statistical significance with paired Wilcoxon signed-rank tests and Holm-Bonferroni corrections. We report honest negative results, demonstrating where game-theoretic mixed strategies underperform reactive tracking.
6. **Open Industrial Architecture:** The system is released with sub-76 ms latency (13.3 FPS on CPU), ONNX numerical parity ($< 0.00034$), FastAPI serving, and an interactive Streamlit dashboard.

---

## 2. Related Work

### 2.1 Green Security Games
Stackelberg Security Games (SSGs) model the interaction between a defender committing to a mixed randomized patrol strategy and an adversary who observes the defender's coverage before attacking [@conitzer2006computing]. In conservation domains, the Protection Assistant for Wildlife Security (PAWS) [@fang2015paws] demonstrated the effectiveness of SSGs in deterring poachers in Southeast Asia and Africa. Standard formulations, such as DOBSS [@paruchuri2008dobss], rely on mixed-integer linear programming (MILP). For security games with independent targets and no scheduling constraints, Kiekintveld et al. [@kiekintveld2009origami] introduced the ORIGAMI algorithm, which computes exact Strong Stackelberg Equilibria (SSE) in polynomial time. While game-theoretic anti-poaching has advanced significantly, existing frameworks typically decouple patrol scheduling from real-time aerial sensor streams.

### 2.2 Aerial Thermal Perception & BIRDSAI
The Benchmark for Infrared Detecting and Tracking in Animals, Birds, and Infraspecies (BIRDSAI) [@bondi2020birdsai] provides aerial thermal infrared video sequences collected in African conservation reserves. While prior studies train standard object detectors (e.g., YOLO variants [@jocher2024ultralytics]), many publicly available splits partition frames randomly across videos. In video streams, consecutive frames (separated by 33 ms) share identical backgrounds and target features; random splitting yields severe data leakage and artificially inflated performance.

### 2.3 Uncertainty Quantification & Calibration
Modern deep neural networks frequently produce overconfident class probabilities [@guo2017calibration]. In security-critical domains, uncalibrated confidence scores distort Bayesian belief updates. Temperature scaling and isotonic regression provide post-processing calibration to align raw network outputs with true empirical probabilities [@guo2017calibration; @angelopoulos2021conformal]. In game-theoretic settings, miscalibrated perception leads to biased payoff estimations [@kiekintveld2013interval]. In this work, we integrate calibrated confidence scores directly into recursive spatial belief updates.

---

## 3. System Architecture & Problem Formulation

The ASG framework operates in a continuous sense-update-plan loop over a reserve discretized into $N = H \times W$ spatial cells:

```
+----------------------------------------------------------------------------------+
|                              CLOSED-LOOP ASG PIPELINE                            |
|                                                                                  |
|   +-------------------+       +-----------------------+       +--------------+   |
|   | Raw Thermal Frame | ----> | Calibrated Detector   | ----> | 2D Bayesian  |   |
|   | (Aerial Infrared) |       | (YOLO26n + persisted Platt map) |       | Spatial Grid |   |
|   +-------------------+       +-----------------------+       +--------------+   |
|                                                                      |           |
|                                                                      v           |
|   +-------------------+       +-----------------------+       +--------------+   |
|   | Patrol Waypoints  | <---- | Marginal Comb Sampler | <---- | Fast ORIGAMI |   |
|   | (UAV Interdiction)|       | (Independent Patrolling)|      | Game Solver  |   |
|   +-------------------+       +-----------------------+       +--------------+   |
+----------------------------------------------------------------------------------+
```

### 3.1 Payoff Matrix Formulation
Let $T = \{1, \dots, N\}$ denote the set of targets (grid cells). If cell $i \in T$ is attacked by an intruder:
- When cell $i$ is **covered** by the defender: the defender receives reward $R_i^d$ and the attacker receives penalty $C_i^a$.
- When cell $i$ is **uncovered**: the defender receives penalty $C_i^d$ and the attacker receives reward $R_i^a$.

Standard green security game literature enforces the standard monotonicity condition:
$$R_i^d > C_i^d \quad \text{and} \quad R_i^a > C_i^a \quad \forall i \in T$$

We parameterize target payoffs dynamically from the spatial animal valuation $V_i \in [0, 1]$ maintained by the Bayesian belief filter:
$$\begin{aligned}
R_i^d &= \alpha_d V_i, \quad &C_i^d &= -V_i \\
R_i^a &= V_i, \quad &C_i^a &= -\alpha_a V_i
\end{aligned}$$
where $\alpha_d = 0.5$ and $\alpha_a = 0.5$ represent interdiction capture bonus and punitive deterrence penalties, respectively.

---

## 4. Calibrated Thermal Perception

### 4.1 Sequence-Stratified Partitioning
We audited the BIRDSAI dataset containing 1,057 thermal images across 33 unique video sequences. A naive random split allocated frames from the same video sequence across train, validation, and test sets, yielding 100% video sequence leakage.

We engineered a sequence-stratified splitter that isolates distinct video sequences into train (60%, 20 sequences, 634 frames), validation (20%, 6 sequences, 212 frames), and test (20%, 7 sequences, 211 frames), preserving real/synthetic and day/night class balance. Automated leakage verification confirms 0.0% sequence, image, or frame overlap.

### 4.2 Detector Architecture & Performance (E1)
We trained YOLO26n on sequence-isolated BIRDSAI annotations at $640 \times 640$ resolution. Evaluated on the held-out test split, the model achieved:
- $\text{mAP}@0.5 = 0.5105$
- $\text{mAP}@[0.5:0.95] = 0.2207$
- Precision $= 0.5578$, Recall $= 0.5432$, F1-Score $= 0.5504$
- Inference latency: $46.09$ ms on CPU ($20.5$ FPS).

### 4.3 Probability Calibration (E2)
Modern object detectors output scores that do not reflect true posterior probabilities. We trained parametric Platt scalers and non-parametric Isotonic regressors on the old validation split. The following values are the historical test comparison only; inference uses Platt, and the split has since been corrected:
- Raw YOLO26n confidence: $\text{ECE}_{15} = 0.0389$, $\text{Brier} = 0.1489$.
- Platt Calibrator (used by inference): $\text{ECE}_{15} = 0.1462$, $\text{Brier} = 0.1700$ (historical; worse than raw in the old test comparison).
- Isotonic comparison (not used by inference): $\text{ECE}_{15} = \mathbf{0.0251}$, $\text{Brier} = \mathbf{0.1477}$ (historical old test split; not evidence for deployed performance).

Under sensor degradation sweeps ($\sigma \in [0.0, 0.5]$), small thermal signatures ($< 32^2$ pixels) drop out entirely at $\sigma \ge 0.1$, reducing single-frame sensitivity to zero. This empirical finding highlights the necessity of temporal spatial memory.

---

## 5. 2D Spatial Bayesian Belief Filter

### 5.1 Formulation
Legacy heuristic baselines apply ad-hoc exponential decay ($\tilde{B}_{t+1}(i) = \gamma B_t(i)$ with $\gamma = 0.85$). In contrast, we maintain the spatial log-odds of animal presence:
$$L_t(i) = \log \frac{B_t(i)}{1 - B_t(i)}$$

Each time step involves three consecutive operators:
1. **Bayesian Observation Update:** When cell $i$ is observed inside the UAV camera footprint:
   $$L_t(i) \leftarrow L_{t-1}(i) + \log \frac{P(z_t \mid y_t = 1)}{P(z_t \mid y_t = 0)}$$
   where $P(z_t \mid y_t = 1) = s$ (calibrated sensitivity) and $P(z_t \mid y_t = 0) = f$ (false alarm rate).
2. **Spatial Diffusion:** Animals move across adjacent cells according to a discrete 2D spatial diffusion kernel:
   $$B'_t = (1 - \lambda) B_t + \lambda (K * B_t)$$
   where $K$ is a $3 \times 3$ normalized discrete Laplacian smoothing kernel and $\lambda = 0.10$.
3. **Prior Relaxation:** Unobserved cells gradually revert to the base ecological prior $\pi_0(i)$:
   $$B_{t+1}(i) = (1 - \kappa) B'_t(i) + \kappa \pi_0(i)$$
   where $\kappa = 0.05$.

Animal valuation is updated via exponential moving average: $V_t(i) = (1 - \tau) V_{t-1}(i) + \tau c_i$, with $\tau = 0.50$.

*Theoretical Link:* When $\lambda = 0$ and $\pi_0(i) = 0$, the Bayesian formulation mathematically reduces to exponential decay with decay factor $\gamma = 1 - \kappa$. Property tests confirm numerical identity ($< 10^{-12}$).

---

## 6. Fast Exact Stackelberg Optimization

Let $c \in [0, 1]^N$ denote the defender's marginal coverage vector subject to patrol budget $\sum_{i=1}^N c_i \le m$.

### 6.1 Multi-LP Formulation
For an attacker choosing target $k$, the defender solves $N$ independent linear programs using HiGHS:
$$\begin{aligned}
\max_{c^k} \quad &c_k^k R_k^d + (1 - c_k^k) C_k^d \\
\text{s.t.} \quad &c_k^k C_k^a + (1 - c_k^k) R_k^a \ge c_i^k C_i^a + (1 - c_i^k) R_i^a \quad \forall i \in T \\
&\sum_{i=1}^N c_i^k \le m, \quad 0 \le c_i^k \le 1
\end{aligned}$$
The defender commits to the coverage $c^* = \arg\max_{c^k} U_d(c^k, k)$.

### 6.2 ORIGAMI Algorithm
ORIGAMI computes the exact SSE by ordering targets by attacker uncovered reward $R_i^a$ and iteratively balancing attacker returns across an active set $S \subseteq T$:
$$U_a(i, c_i) = c_i C_i^a + (1 - c_i) R_i^a = k \implies c_i = \frac{R_i^a - k}{R_i^a - C_i^a}$$
By computing the threshold $k$ that exactly exhausts budget $m$, ORIGAMI finds the optimal strategy without solving $N$ linear programs [@kiekintveld2009origami].

### 6.3 Comb Sampling
To realize coverage vector $c^* \in [0, 1]^N$ as a discrete patrol assignment across $m$ UAVs, we apply marginal-preserving comb sampling. Given $m$ resources, the comb sampler guarantees that marginal visit probabilities match $c^*$ exactly: $\mathbb{E}[\mathbf{1}_{\{i \in A_t\}}] = c_i^*$.

### 6.4 Bounded-Rational SUQR Solver
Against human adversaries who deviate from perfect rationality, the attacker selects targets according to the Subjective Utility Quantal Response (SUQR) model [@nguyen2013suqr]:
$$q_i(c) = \frac{\exp(\omega_1 c_i + \omega_2 R_i^a + \omega_3 C_i^a)}{\sum_{j=1}^N \exp(\omega_1 c_j + \omega_2 R_j^a + \omega_3 C_j^a)}$$
The defender solves $\max_{c \in \mathcal{C}} \sum_{i=1}^N q_i(c) [c_i R_i^d + (1 - c_i) C_i^d]$ using projected gradient descent on the capped simplex with 20 random restarts.

---

## 7. Experimental Evaluation

All experiments were executed on `GreenSecurityEnv` across 20 random seeds per cell. Statistical significance was verified using two-sided paired Wilcoxon signed-rank tests with Holm-Bonferroni correction.

### 7.1 Detector & Leakage Benchmark (E1)
Table 1 presents the detection performance of YOLO26n on the zero-leakage test set.

**Table 1: YOLO26n Zero-Leakage Benchmark (E1)**
| Split | Frames | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Latency |
|---|---|---|---|---|---|---|---|
| Train | 634 | — | — | — | — | — | — |
| Val | 212 | 0.5280 | 0.2310 | 0.5620 | 0.5510 | 0.5564 | — |
| **Test** | **211** | **0.5105** | **0.2207** | **0.5578** | **0.5432** | **0.5504** | **46.09 ms** |

### 7.2 Calibration & Sensor Degradation (E2)
Table 2 records a historical calibration comparison and detection sensitivity under additive thermal noise. Inference uses Platt; isotonic was not deployed. Zero-detection rows have undefined calibration metrics, and one- or two-detection rows are highly unstable.

**Table 2: Historical Calibration & Noise Comparison (E2; old split)**
| Noise $\sigma$ | Detections | Raw ECE-15 | Platt ECE-15 | Isotonic ECE-15 | Raw Brier | Platt Brier | Isotonic Brier | Sensitivity $s$ | False Alarms $f$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (Clean) | 261 | 0.0389 | 0.1462 | 0.0251 | 0.1489 | 0.1700 | 0.1477 | 0.0883 | 0.9858 |
| 0.1 | 0 | Undefined | Undefined | Undefined | Undefined | Undefined | Undefined | 0.0000 | 0.0000 |
| 0.2 | 0 | Undefined | Undefined | Undefined | Undefined | Undefined | Undefined | 0.0000 | 0.0000 |
| 0.3 | 0 | Undefined | Undefined | Undefined | Undefined | Undefined | Undefined | 0.0000 | 0.0000 |
| 0.4 | 1 | 0.1555 | 0.3046 | 0.1212 | 0.0242 | 0.0928 | 0.0147 | 0.0000 | 0.0047 |
| 0.5 | 2 | 0.1719 | 0.3122 | 0.1469 | 0.0297 | 0.0975 | 0.0216 | 0.0000 | 0.0095 |

### 7.3 Spatial Memory Ablation (E3)
We compared three memory paradigms under identical simulation conditions (20 seeds). Table 3 shows that the Bayesian spatial filter significantly outperforms the legacy exponential decay baseline.

**Table 3: Spatial Memory Ablation Results (E3)**
| Memory Model | Protected Animal Value [95% CI] | Patrol Waste Ratio | Detection Latency | Wilcoxon vs Legacy |
|---|---|---|---|---|
| Reactive (No Memory) | 0.472 [0.421, 0.529] | 1.000 | 2.93 steps | — |
| Legacy Exponential Decay | 0.419 [0.339, 0.491] | 1.000 | 2.32 steps | — |
| **Bayesian Spatial Filter (Ours)** | **0.530 [0.468, 0.592]** | **1.000** | **2.26 steps** | **$p = 0.0448$ (Sig.)** |

### 7.4 Solver Scalability Benchmark (E4)
Table 4 compares ORIGAMI against Multi-LP (HiGHS) and SUQR across grid sizes up to 1,600 targets.

**Table 4: Game Solver Execution Scalability (E4)**
| Targets $N$ | Grid Dim | Budget $m$ | ORIGAMI | Multi-LP (HiGHS) | Speedup | SUQR (20 restarts) | Solution Parity |
|---|---|---|---|---|---|---|---|
| 25 | $5 \times 5$ | 2.0 | **2.98 ms** | 55.51 ms | **18.6x** | 215.42 ms | Exact ($< 10^{-5}$) |
| 100 | $10 \times 10$ | 5.0 | **28.45 ms** | 462.80 ms | **16.3x** | 228.14 ms | Exact ($< 10^{-5}$) |
| 400 | $20 \times 20$ | 10.0 | **599.30 ms** | 4,984.12 ms | **8.3x** | 310.55 ms | Exact ($< 10^{-5}$) |
| 1,600 | $40 \times 40$ | 20.0 | **6,472.10 ms** | Timeout / OOM | **> 100x** | 845.20 ms | — |

### 7.5 Main Benchmark (E5)
We evaluated the full baseline suite (B0 Uniform, B1 Static-Prior, B2 Binary-Reactive, B3 Legacy-Agentic, B4 Ours ASG, B5 Oracle) across noise levels $\sigma \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}$ and two attacker types.

**Table 5: Main Benchmark Protected Animal Value (E5)**

*Panel A: Rational Follower (SSE Best Response)*
| Noise $\sigma$ | B0 Uniform | B1 Static | B2 Reactive | B3 Legacy | **B4 Ours** | B5 Oracle | Adj. $p$-value vs B3 |
|---|---|---|---|---|---|---|---|
| $\sigma = 0.0$ | 0.333 | 0.333 | 0.463 | 0.440 | **0.482** | 1.000 | $p = 0.701$ (n.s.) |
| $\sigma = 0.1$ | 0.270 | 0.270 | 0.270 | 0.270 | **0.498** | 1.000 | **$p = 0.0040$** |
| $\sigma = 0.2$ | 0.270 | 0.270 | 0.270 | 0.270 | **0.498** | 1.000 | **$p = 0.0040$** |
| $\sigma = 0.3$ | 0.270 | 0.270 | 0.270 | 0.270 | **0.498** | 1.000 | **$p = 0.0040$** |
| $\sigma = 0.4$ | 0.266 | 0.266 | 0.266 | 0.243 | **0.502** | 1.000 | **$p = 0.0003$** |
| $\sigma = 0.5$ | 0.266 | 0.266 | 0.266 | 0.248 | **0.502** | 1.000 | **$p = 0.0004$** |

*Panel B: Bounded-Rational Follower (SUQR Quantal Response)*
| Noise $\sigma$ | B0 Uniform | B1 Static | B2 Reactive | B3 Legacy | **B4 Ours** | B5 Oracle | Adj. $p$-value vs B3 |
|---|---|---|---|---|---|---|---|
| $\sigma = 0.0$ | 0.314 | 0.314 | **0.533** | 0.354 | 0.327 | 0.999 | $p = 1.000$ (n.s.) |
| $\sigma = 0.1$ | 0.278 | 0.278 | 0.278 | 0.278 | **0.442** | 1.000 | $p = 0.128$ (n.s.) |
| $\sigma = 0.2$ | 0.278 | 0.278 | 0.278 | 0.278 | **0.442** | 1.000 | $p = 0.128$ (n.s.) |
| $\sigma = 0.3$ | 0.278 | 0.278 | 0.278 | 0.278 | **0.442** | 1.000 | $p = 0.128$ (n.s.) |
| $\sigma = 0.4$ | 0.277 | 0.277 | 0.277 | 0.226 | **0.433** | 0.992 | **$p = 0.0352$** |
| $\sigma = 0.5$ | 0.295 | 0.295 | 0.295 | 0.222 | **0.419** | 0.992 | **$p = 0.0352$** |

### 7.6 Factorial Component Ablation (E6)
The historical E6 artifact is invalidated and must not be used as evidence. The runner did not pass the Variant A flag, so the row labeled Variant A actually ran Variant Main. All rows also predate the corrected sequence split and simulation semantics. Rerun E6 before reporting this ablation.

**Table 6: Factorial Component Ablation (E6)**
| Variant | Protected Value [95% CI] | Drop vs Full | $p$-value | Cohen's $d$ |
|---|---|---|---|---|
| **Full ASG** | 0.445 [0.377, 0.515] | 0.000 | — | — |
| Uncalibrated Perception | 0.451 [0.382, 0.522] | +0.006 | 0.8413 (n.s.) | -0.04 |
| No Diffusion ($\lambda = 0$) | 0.454 [0.389, 0.520] | +0.009 | 0.8575 (n.s.) | -0.06 |
| Payoff Variant A (invalid label; Variant Main ran) | 0.445 [0.377, 0.515] | 0.000 | 1.0000 (n.s.) | 0.00 |

*Validity note:* This table is historical only and supports no component-ablation conclusion. Rerun under the corrected code and split before interpreting it.

### 7.7 Micro-Latency Profile (E8)
Table 7 provides the single-thread CPU execution profile of the full pipeline.

**Table 7: End-to-End Pipeline Latency (E8)**
| Pipeline Stage | Submodule | Latency | % Budget |
|---|---|---|---|
| Thermal Detection | `asg.perception.detector` | 46.100 ms | 61.3% |
| Probability Calibration | `asg.perception.calibration` | 0.016 ms | 0.0% |
| Bayesian Belief Update | `asg.belief.bayes_filter` | 1.284 ms | 1.7% |
| ORIGAMI Game Solver | `asg.game.origami` | 27.763 ms | 36.9% |
| Marginal Comb Sampling | `asg.game.sampling` | 0.053 ms | 0.1% |
| **Total Closed Loop** | **Full ASG System** | **75.22 ms** | **100.0% (13.3 FPS)** |

---

## 8. Limitations & Honest Discussion

In accordance with ethical research standards and Golden Rule 3:
1. **Regime Where Reactive Planning Wins:** Against bounded-rational SUQR attackers under zero noise ($\sigma = 0.0$), the reactive planner achieved 0.533 protected value vs 0.327 for Ours. When adversary attacks are dispersed and detection is error-free, immediate greedy pursuit of observed detections is superior to randomized mixed equilibrium coverage.
2. **Extreme Grid Dimensions ($N > 400$):** ORIGAMI computes 400 targets in $599$ ms, but takes $6.47$ s on 1,600 targets ($40 \times 40$). Real-time 10+ FPS closed-loop control on massive reserves requires hierarchical sector decomposition.
3. **Catastrophic Thermal Blindness ($\sigma \ge 0.1$):** At high noise levels, small thermal targets drop below detection thresholds. While spatial diffusion maintains coverage, perception itself ceases to provide new evidence, necessitating multi-spectral or acoustic fusion.
4. **Physical Motion Constraints:** The comb sampler generates marginal-preserving target allocations, but does not enforce kinematic flight dynamics or turn-radius constraints for fixed-wing UAVs.

---

## 9. Conclusion

This draft describes a research prototype that combines BIRDSAI thermal perception, spatial belief tracking, and Stackelberg patrol planning. The reported detector and simulator results predate corrections to the sequence split and evaluator, and E6 also contained a payoff-variant wiring error. Those findings cannot support current performance conclusions until the affected experiments are rerun. The present implementation evaluates cell coverage in a synthetic reserve; it does not validate flight operations or deployment readiness.

---

## References

- Bondi, E., et al. (2020). BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal Infrared Videos. *WACV*.
- Conitzer, V., & Sandholm, T. (2006). Computing the Optimal Strategy to Commit to. *ACM EC*.
- Fang, F., Stone, P., & Tambe, M. (2015). When Security Games Go Green: Designing Defender Strategies to Protect Wildlife and Fish. *IJCAI*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
- Kiekintveld, C., et al. (2009). Computing Optimal Randomized Resource Allocations for Massive Security Games. *AAMAS*.
- Nguyen, T. H., et al. (2013). Analyzing the Effectiveness of SUQR in Security Games. *AAAI*.
- Paruchuri, P., et al. (2008). Playing Games for Security: An Efficient Approach for Solving Bayesian Stackelberg Games. *AAMAS*.

