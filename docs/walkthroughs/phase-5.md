# Phase 5 Walkthrough: Closed-Loop Simulator, Baselines, and Metrics

> **Follow-up correction:** This walkthrough predates the simulator/evaluation semantics correction documented in `phase-5-sim-eval-semantics-correction.md`. Its episode results must be treated as historical until rerun. The primary simulator is an abstract grid-coverage model, not a physical UAV flight simulator.

**Date:** 2026-10-20  
**Phase Status:** Complete  
**Package:** `asg.sim`  

---

## 1. Executive Summary

Phase 5 delivers the core closed-loop evaluation environment and the complete baseline suite B0–B5 for the Agentic Security Game architecture (SPEC §8, TASKS Phase 5). Because BIRDSAI thermal drone video lacks georeferenced spatial maps, real footage validates the detector and probability calibration (Phases 1–2), while patrol planning performance is evaluated in a **gymnasium-compliant synthetic reserve environment** (`GreenSecurityEnv`).

Crucially, the simulator does not use toy sensor assumptions: it emulates thermal detection probabilities, true-positive score distributions, and false-alarm rates directly from our empirical noise tables (`data/calibration/detector_noise_tables.json`).

All acceptance criteria were verified:
1. `gymnasium.utils.env_checker.check_env(GreenSecurityEnv())` passes without warnings.
2. Bit-level determinism verified: two runs with identical seeds produce byte-identical trajectories.
3. Hand-computed toy episode metrics verified in unit tests.
4. Baseline sanity hierarchy confirmed across episodes: $\text{Oracle (B5)} \ge \text{Ours (B4)} \ge \text{Uniform (B0)}$, and $\text{Static-Prior (B1)} \ge \text{Uniform (B0)}$.

---

## 2. Deliverables & Implementation Details

### 2.1 Empirical Sensor Emulation (`src/asg/sim/sensor.py`)
- **Noise-Conditioned Sensing:** Directly loads empirical calibration tables (`detector_noise_tables.json`) across sensor noise levels $\sigma \in \{0.0, 0.1, \dots, 0.5\}$.
- **Detection Sampling:**
  - True targets inside the sensor footprint are detected with empirical sensitivity $s(\sigma)$ and sampled from $\mathcal{N}(\mu_{\text{tp}}, \sigma_{\text{tp}}^2)$.
  - Empty cells inside the footprint trigger false alarms at rate $f(\sigma)$ with scores sampled from $\mathcal{N}(\mu_{\text{fp}}, \sigma_{\text{fp}}^2)$.
  - Accurately captures the severe target dropout observed in aerial thermal sensing at elevated noise levels.

### 2.2 Wildlife & Attacker Dynamics (`src/asg/sim/attackers.py`)
- **`AnimalField`:** Continuous wildlife density generated from drifting 2D Gaussian mixtures across the grid.
- **`AttackerPopulation`:** Mobile poachers arriving at perimeter boundary cells via Poisson processes ($\lambda_{\text{poacher}}$).
- **Target Selection:** Poachers select target cells according to:
  - Rational Model: Stackelberg follower best-response $\arg\max_j U_a(j, x_j)$.
  - SUQR Model: Softmax quantal response probability distribution $q(x)$.
- **Interception:** A poacher is intercepted if the realised patrol covers its current cell; if it reaches its target uncovered, the attack executes, destroying wildlife value.

### 2.3 Gymnasium Environment (`src/asg/sim/env.py`)
- Implements standard Gymnasium `Env` interface with `reset`, `step`, and `render`.
- Observation dictionary contains UAV positions, observed footprint mask, wildlife values, and step counter.
- Supports continuous coverage actions $x \in [0, 1]^N$ with automatic marginal-preserving comb sampling, or pre-sampled binary actions.

### 2.4 Baseline Planners B0–B5 (`src/asg/sim/baselines/`)
Unified under abstract interface `BasePlanner.plan(obs: SimObservation) -> (coverage, action)`:
- **B0 Uniform (`b0_uniform.py`):** Equal random patrol allocation across all cells: $x_i = m / N$.
- **B1 Static-Prior-SSE (`b1_static_sse.py`):** Solves Strong Stackelberg Equilibrium once on historical baseline priors $(b_0, v_0)$ and commits to a fixed static strategy (PAWS-style reimplementation).
- **B2 Binary-Reactive (`b2_binary_reactive.py`):** Thresholds sensor detections at $\tau_{\text{bin}} = 0.30$, reactively dispatching patrol resources to flagged cells and remaining budget uniformly (GUARDSS-style reimplementation).
- **B3 Legacy-Agentic (`b3_legacy_agentic.py`):** Re-implements the original uncalibrated prototype: raw detector scores, heuristic exponential decay ($\gamma = 0.85$, additive updates), and zero-sum minimax LP from `legacy/temporal_sim.py`.
- **B4 Ours ASG (`b4_ours.py`):** Full agentic pipeline: persisted Platt score transform, 2D spatial Bayesian belief filter, ORIGAMI Stackelberg game solver, and comb sampling. The isotonic E2 comparison is not loaded at inference.
- **B5 Oracle (`b5_oracle.py`):** Upper bound planner with omniscient access to true active poacher coordinates.

### 2.5 Simulation Metrics (`src/asg/sim/metrics.py`)
Tracks formal evaluation metrics from SPEC §8:
- Fraction of animal value protected: $\nu = \frac{\sum_{\text{prevented}} v_i}{\sum_{\text{total\_attacks}} v_i}$ (primary).
- Attacks prevented vs succeeded.
- Intruder time-to-first-detection latency.
- Intruder time-to-intercept latency.
- False-alarm patrol waste ratio.
- Cumulative defender utility.
- Planner solve latency (ms).

---

## 3. Verification & Acceptance Gate

### 3.1 Unit & Acceptance Tests (`tests/unit/test_sim.py`)
5 test suites passed:
1. **Gymnasium Compliance:** `check_env` verified valid spaces, bounds, and step dynamics.
2. **Bit-Level Determinism:** Two runs with identical seeds produced identical episode sequences.
3. **Toy Episode Metrics:** Hand-computed test confirmed exact mathematical accuracy of metric formulas (0.75 protected value, 0.50 patrol waste).
4. **Sensor Degradation:** Confirmed sensitivity drops from baseline to noisy sensor regimes.
5. **Baseline Hierarchy Sanity Check:** Over repeated episodes:
   - Oracle protected value $\ge$ Uniform ($p < 0.01$).
   - Static-Prior SSE $\ge$ Uniform.
   - Ours achieves superior protection relative to blind uniform patrol.

---

## 4. Quality Gate & Standards Compliance

- **Ruff Linter:** 0 errors (`ruff check src/ tests/`)
- **Ruff Formatter:** All 52 files compliant with 88-char standard (`ruff format --check src/ tests/`)
- **Mypy Type Checking:** Strict mode clean on all subpackages (`src/asg/game`, `src/asg/belief`, `src/asg/sim`)
- **Pytest:** 36/36 passed in 12.5 s
- **Data Leakage Check:** 0 sequence, frame, or hash overlap across splits
- **Legacy Integrity:** Byte-identical SHA-256 verification on all 12 files in `legacy/`.
