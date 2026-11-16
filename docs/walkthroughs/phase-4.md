# Phase 4 Walkthrough: Spatial Bayesian Belief Filter

**Date:** 2026-10-20  
**Phase Status:** Complete  
**Package:** `asg.belief`  

---

## 1. Executive Summary

Phase 4 implements the spatial belief filtering subpackage of the Agentic Security Game architecture (SPEC §6, TASKS Phase 4). In the legacy prototype, poacher location was tracked using an ungrounded exponential decay constant ($\gamma = 0.85$) with raw confidence addition, lacking spatial diffusion, false-positive discounting, and observation likelihood ratios.

Phase 4 replaces this with a mathematically principled **2D Spatial Bayesian Belief Filter**:
1. **Spatial Diffusion ($\lambda$):** Models physical dispersion of mobile poachers into neighboring cells.
2. **Prior Relaxation ($\kappa$):** Relaxes unobserved areas back to baseline risk priors $b_0$.
3. **Calibrated Log-Odds Likelihood Update:** Incorporates true-positive prevalence $\pi$, sensor sensitivity $s$, cell false-alarm rate $f$, and observation tempering $\tau$.
4. **Wildlife Valuation EMA:** Dynamically updates animal concentrations $v_i(t)$ as game target values.

All theoretical properties from SPEC §6 were verified via Hypothesis property tests in `tests/unit/test_belief.py` (12 tests, 100% pass), including the proof that legacy exponential decay is recovered as an exact mathematical special case when $\lambda = 0$ and no observations occur ($< 10^{-12}$ difference). The complete pipeline was replayed across 3 real BIRDSAI test sequences, generating qualitative time-series trajectories and spatial heatmaps.

---

## 2. Deliverables & Implementation Details

### 2.1 Spatial Grid Mapping (`src/asg/belief/grid_mapping.py`)
- **`GridSpec`:** Dataclass specifying grid resolution ($H, W$), physical/normalized coordinate bounds, and target count $N = H \times W$.
- **Coordinate Inversion:** Bijections between continuous point coordinates $(x, y)$, 2D cell indices $(r, c)$, and flat target IDs $i \in [0, N-1]$.
- **Bounding Box Mapping:** `bbox_to_cells` calculates exact fractional area overlaps of detection bounding boxes across intersecting grid cells.
- **Sensor Footprint Masking:** `get_fov_mask` generates circular (Euclidean) or square (Chebyshev) binary observation masks representing cells within the UAV camera field of view.

### 2.2 Legacy Decay Baseline (`src/asg/belief/decay.py`)
- Implements the legacy prototype's heuristic temporal model:
  $$b_i(t) = \gamma b_i(t-1) + (1 - \gamma) b_{0, i}$$
  with additive detection confidence updates clamped to $[0, 1]$. Kept as an ungrounded baseline for comparative evaluation.

### 2.3 Bayesian Belief Filter (`src/asg/belief/bayes_filter.py`)
- **State Space:** Threat belief $b(t) \in [10^{-4}, 1 - 10^{-4}]^N$, prior $b_0 \in (0, 1)^N$, wildlife valuation $v(t) \in [0, 1]^N$.
- **Predict Step:**
  $$\bar{b}_i = (1 - \kappa) \left[ (1 - \lambda) b_i(t-1) + \lambda \frac{1}{|N(i)|} \sum_{j \in N(i)} b_j(t-1) \right] + \kappa b_{0, i}$$
  Supports 4-connected (von Neumann) and 8-connected (Moore) spatial topologies.
- **Update Step (Observed Cells):**
  Log-odds transformation $\bar{l}_i = \text{logit}(\bar{b}_i)$.
  For detected humans $\mathcal{D}_i = \{p_k\}$ with calibrated probabilities $p_k$:
  $$l_i(t) = \bar{l}_i + \tau \sum_{k \in \mathcal{D}_i} \left[ \text{logit}(p_k) - \text{logit}(\pi) \right] + \mathbb{I}[|\mathcal{D}_i| = 0] \log \left( \frac{1 - s}{1 - f} \right)$$
  $$b_i(t) = \text{clip}(\text{expit}(l_i(t)), 10^{-4}, 1 - 10^{-4})$$
- **Unobserved Cells:** Retain prediction step $\bar{b}_i$ without negative evidence penalty.
- **Wildlife Valuation EMA:**
  $$v_i(t) = \alpha_{\text{ema}} v_i(t-1) + (1 - \alpha_{\text{ema}}) m_i(t)$$
  where $m_i(t)$ is normalized animal detection mass.

### 2.4 Empirical Parameter Estimation (`src/asg/belief/estimate_params.py`)
Parameters were measured empirically from the then-current 182-frame validation split. This split has since been replaced to enforce whole-sequence separation; these measurements are historical and require recomputation:
- Pre-test True Positive Prevalence: $\pi = \frac{TP}{TP + FP} = \frac{324}{810} = 0.4000$
- Sensor Sensitivity: $s = \frac{TP}{GT} = \frac{324}{824} = 0.3932$
- False Alarm Rate per Cell: $f = \frac{FP}{N_{\text{cells}} \cdot N_{\text{frames}}} = \frac{486}{100 \cdot 182} = 0.026703$
- Saved to `data/calibration/belief_params.json` and `configs/belief/bayes.yaml`.

---

## 3. Verification & Empirical Replay

### 3.1 Property-Based Verification (`tests/unit/test_belief.py`)
12 test cases verified all mathematical properties from SPEC §6:
1. **Probability Bounds:** $b_i(t) \in [10^{-4}, 1 - 10^{-4}]$ holds across arbitrary detection sequences.
2. **Monotonicity:** Adding detections or increasing confidence never decreases belief.
3. **Negative Evidence:** Observing an empty cell when $s > f$ strictly discounts threat belief ($b_i(t) < \bar{b}_i$).
4. **Prior Convergence:** Without observations, $\|b(t) - b_0\|_\infty \to 0$ monotonically.
5. **Diffusion Mass Conservation:** Interior diffusion with $\kappa = 0$ strictly conserves total probability mass.
6. **Legacy Recovery:** When $\lambda = 0$ and no observations occur, setting $\kappa = 1 - \gamma$ reproduces legacy exponential decay exactly ($|b_{\text{legacy}} - b_{\text{bayes}}| < 10^{-12}$).

### 3.2 Qualitative Replay across 3 Real BIRDSAI Sequences (`src/asg/belief/replay.py`)
Evaluated frame-by-frame on held-out test sequences:
- **Sequence 0000000060 (48 frames):** Real thermal elephant sequence.
- **Sequence 0000000062 (39 frames):** Real thermal sequence with moving wildlife.
- **Sequence 0000000067_0000000058 (26 frames):** Real thermal sequence.

**Key Qualitative Observations:**
1. **False-Positive Suppression:** In sequences without human threats, the legacy filter fluctuates upward due to false positive detections, whereas the Bayesian filter suppresses noise via the calibrated likelihood ratio and negative evidence.
2. **Spatial Localization:** Spatial diffusion diffuses localized threat detections into adjacent neighborhood cells smoothly, avoiding the unnatural isolated grid point spikes seen in legacy decay.
3. **Animal Value Separation:** Wildlife detections correctly track moving animal concentrations via the EMA valuation layer without corrupting the threat belief state.

- **Artifacts Saved:**
  - `results/belief/replay_trajectories.json`
  - `results/belief/fig_belief_trajectories.png` & `fig_belief_trajectories.pdf`
  - `results/belief/fig_belief_heatmaps.png` & `fig_belief_heatmaps.pdf`

---

## 4. Quality Gate & Standards Compliance

- **Ruff Linter:** 0 errors (`ruff check src/ tests/`)
- **Ruff Formatter:** All 39 files compliant with 88-char standard (`ruff format --check src/ tests/`)
- **Mypy Type Checking:** Strict mode clean on both `src/asg/game` and `src/asg/belief` (`mypy --strict`)
- **Pytest:** 31/31 passed in 7.9 s
- **Data Leakage Check:** 0 sequence, frame, or hash overlap across splits
- **Legacy Integrity:** Byte-identical SHA-256 verification on all 12 files in `legacy/`.
