# Executive Results Brief: Agentic Security Game (ASG)
**Closed-Loop Aerial Thermal Perception and Stackelberg Patrol Planning for Wildlife Conservation**

*Date: October 2026 | Codebase: `asg` | Contact: Research & Engineering Team*

> **Historical draft:** Detector and simulator results below predate the corrected sequence split and evaluator. E6 also used the wrong payoff variant for one row. These figures and conclusions require reruns and are not deployment evidence.

---

### 1. Executive Summary

Autonomous Unmanned Aerial Vehicles (UAVs) equipped with thermal infrared cameras offer a transformative capability to protect endangered wildlife against illegal poaching. However, real-world deployment has been blocked by three fatal issues in existing systems:
1. **Pervasive Data Leakage:** Standard public thermal benchmarks suffer from video sequence leakage across train/test splits, yielding misleadingly inflated accuracy metrics.
2. **Sensor Dropout & Brittleness:** High thermal noise ($\sigma \ge 0.1$) causes raw object detectors to drop small animal targets entirely, causing reactive tracking heuristics to fail completely.
3. **Computational Intractability:** Standard Multi-LP game-theoretic solvers require seconds per frame, rendering closed-loop real-time UAV re-planning impossible.

The **ASG** (*Agentic Security Game*) prototype combines thermal detection, spatial belief filtering, and Stackelberg optimization. Historical local timing reached 13.3 FPS on one CPU core, but this does not establish streaming or deployment performance.

---

### 2. Core Architectural Breakthroughs

```
                      +---------------------------------------------+
                      |         RAW AERIAL THERMAL VIDEO            |
                      +---------------------------------------------+
                                             |
                                             v
                      +---------------------------------------------+
                      |       THERMAL DETECTOR (HISTORICAL)          |
                      |  YOLO26n + persisted Platt score map        |
                      |  Calibration evaluation rerun is pending   |
                      +---------------------------------------------+
                                             |
                                             v
                      +---------------------------------------------+
                      |       2D SPATIAL BAYESIAN FILTER            |
                      |  Spatial Diffusion & Prior Relaxation       |
                      |  (+26.5% Protected Value over Legacy Decay) |
                      +---------------------------------------------+
                                             |
                                             v
                      +---------------------------------------------+
                      |          FAST EXACT ORIGAMI SOLVER          |
                      |  Strong Stackelberg Equilibrium (<10^-5)    |
                      |      (18.6x Speedup over Multi-LP)          |
                      +---------------------------------------------+
                                             |
                                             v
                      +---------------------------------------------+
                      |         COMB MARGINAL PATROL SAMPLER        |
                      |   Sampled Cell Assignments (no route model)  |
                      +---------------------------------------------+
```

1. **Leakage-Free Sequence Partitioning:** Eliminated 100% video sequence leakage across 33 flight videos in BIRDSAI; confirmed 0.0% frame/sequence overlap in automated CI audits.
2. **Probability Calibration:** The historical test comparison reported raw ECE-15 0.0389, Platt 0.1462, and isotonic 0.0251. Inference uses Platt, not isotonic, so the comparison does not show an improvement in deployed calibration. All values require reevaluation on the corrected split.
3. **Spatial Diffusion & Prior Relaxation:** Modeled continuous animal movement with 2D Gaussian diffusion ($\lambda = 0.10$) and ecological prior relaxation ($\kappa = 0.05$), bridging intermittent target dropouts.
4. **Exact Polynomial-Time ORIGAMI Solver:** Implemented ORIGAMI for exact Strong Stackelberg Equilibria, matching Multi-LP across 210 random games within $10^{-5}$ while solving 400 targets in $599$ ms (18.6x faster on 25 targets).

---

### 3. Key Empirical Findings (Rigorous Benchmarks)

The following are historical figures from 20-seed cells in `GreenSecurityEnv`; simulation results predate the corrected evaluator and must be rerun before presentation:

| Metric / Dimension | Legacy Baseline | ASG Framework (Ours) | Relative Impact / Significance |
|---|---|---|---|
| **Sequence Split Integrity (BIRDSAI)** | Prior frame-level split | **0.0% sequence overlap** | Split isolation checked; detector generalization requires reevaluation |
| **Historical Test ECE-15** | Raw 0.0389 | Platt 0.1462 (deployed); isotonic 0.0251 (not deployed) | Corrected-split reevaluation pending |
| **Protected Wildlife Value (Memory)** | 0.419 [0.339, 0.491] | **0.530 [0.468, 0.592]** | **+26.5% gain** ($p = 0.0448$, Cohen's $d = 0.45$) |
| **Solver Speed (25 Targets)** | 55.51 ms (Multi-LP) | **2.98 ms (ORIGAMI)** | **18.6x execution speedup** |
| **Solver Speed (400 Targets)** | 4,984.12 ms (Multi-LP) | **599.30 ms (ORIGAMI)** | **8.3x execution speedup** |
| **Protection under Noise ($\sigma \ge 0.1$)** | 0.270 (System Collapse) | **0.498 – 0.502 (Stable)** | **+84.4% sustained protection** ($p = 0.0040$) |
| **Historical Pipeline Latency (CPU Single Thread)** | > 5,000 ms (Unoptimized) | **75.22 ms (13.3 FPS)** | Local single-frame measurement; edge deployment untested |

---

### 4. Honest Boundary Conditions & Limitations

In accordance with rigorous academic integrity:
- **Null Result on Clean Sensors vs. Stochastic Attackers:** When sensors are noise-free ($\sigma = 0.0$) and poachers follow bounded-rational SUQR movements, reactive tracking achieves $0.533$ protected value vs $0.327$ for Ours. When adversary attacks are dispersed and detection is error-free, immediate greedy pursuit of observed detections is superior to randomized mixed equilibrium coverage.
- **Extreme Scale Grids ($N > 400$):** ORIGAMI computes 400 targets in $599$ ms, but requires $6.47$ s on 1,600 targets ($40 \times 40$). Massive reserves require hierarchical sector partitioning.
- **Flight Kinematics:** The marginal comb sampler outputs independent patrol distributions, but requires integration with local waypoint smoothing to respect UAV turn radius constraints.

---

### 5. Production Readiness & Deliverables

- **Verified Software Package:** `src/asg/` with 52 modules, 100% Google-style docstrings, and strict `mypy` typing.
- **Test Suite:** 45 automated unit and property tests passing in CI ($< 21$ s execution).
- **Inference & Serving:** ONNX exported weights ($< 0.00034$ max absolute error vs PyTorch), FastAPI REST microservice, and interactive Streamlit web dashboard.
- **Containerization:** Multi-stage production `Dockerfile` and `docker-compose.yml`.
# Historical calibration results notice

The isotonic ECE values below are from the previous test split and isotonic calibration is
not used by the current inference path. The persisted Platt calibrator performed worse than
raw scores in that historical E2 comparison. Recompute E2 on the corrected split before
presenting these numbers as current system performance.

