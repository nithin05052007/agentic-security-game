> Historical research material. Use [current verified status](PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# Historical Local Performance & Latency Benchmark

**Hardware:** Local Intel CPU (Windows 11, x86_64, CPU inference)  
**Date:** October 20, 2026  
**Artifact Source:** `results/E8/e8_latency_breakdown.json`  

---

## 1. End-to-End Pipeline Latency

Evaluated on single-frame execution over standard 640x640 thermal infrared imagery and a 10x10 reserve grid (100 cells) with budget $m = 2.0$:

| Pipeline Stage | Module / Function | Measured Latency | Fraction of Runtime |
| :--- | :--- | :---: | :---: |
| **1. Thermal Object Detection** | `asg.perception.detector.YOLO26` (PyTorch CPU) | 46.10 ms | 61.3% |
| **2. Probability Calibration** | `asg.perception.calibration.PlattCalibrator` | 0.016 ms | < 0.1% |
| **3. Spatial Belief Filter** | `asg.belief.bayes_filter.BayesianBeliefFilter` | 1.28 ms | 1.7% |
| **4. ORIGAMI Game Solver** | `asg.game.origami.solve_origami` ($N=100$) | 27.76 ms | 36.9% |
| **5. Comb Patrol Sampling** | `asg.game.sampling.sample_comb_patrol` | 0.053 ms | 0.1% |
| **Total End-to-End** | **Single-Frame Sense-to-Coverage Path** | **75.22 ms** | **100.0%** |
| **Reciprocal Latency** | **1 / Single-Frame Latency** | **13.29 frames/s (derived)** | &mdash; |

---

## 2. Scope of This Measurement

* This is a historical local single-frame CPU measurement, not a streaming or UAV deployment test.
* Buffering, dropped frames, network latency, and sustained throughput were not measured here.
* Edge hardware (such as NVIDIA Jetson Orin Nano) remains untested and is future work.
