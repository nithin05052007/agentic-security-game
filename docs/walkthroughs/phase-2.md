# Phase 2 Walkthrough: Calibration and Uncertainty

**Date:** 2026-10-20  
**Status:** Historical report; calibration results predate the corrected split and inference wiring correction  

> The old E2 test comparison reported raw ECE-15 0.0389, Platt 0.1462, and isotonic 0.0251. Inference uses Platt; isotonic was not serialized or loaded, so the old report did not demonstrate an improvement in the deployed pipeline. All values require recomputation on the corrected whole-sequence split. Empty-detection noise conditions also previously recorded metric values as 0.0; future runs now record those metrics as null/undefined.

---

## 1. What Was Done

1. **Detection-to-Ground-Truth Matching (`src/asg/perception/calibration.py`)**:
   - Implemented greedy matching associating predictions to ground-truth annotations at $\text{IoU} \ge 0.5$ per class.
   - Predictions sorted by score; duplicate detections assigned to the same GT box are marked as False Positives ($y_i = 0$).
   - Ground-truth boxes left unassociated are counted as False Negatives to evaluate empirical detection sensitivity $s$.
   - Validated across 7 unit tests in `tests/unit/test_matching.py`.

2. **Probability Calibrators (`src/asg/perception/calibration.py`)**:
   - `PlattCalibrator`: Fitted maximum likelihood parameters ($a = 2.1597, b = -1.1613$) on 810 validation split detections.
   - `IsotonicCalibrator`: Non-parametric step function fitted via Pool Adjacent Violators algorithm (PAV).
   - Fit strictly on **validation split**, evaluated on **held-out test split**.

3. **Sensor Noise Sweeps & Simulation Tables (Experiment E2)**:
   - Evaluated detector across $\sigma \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}$ by injecting Gaussian noise into thermal test frames.
   - Built and hashed the empirical detector simulation tables at `data/calibration/detector_noise_tables.json` (SHA-256: `de0d2002b6f79e262c57...`).
   - Saved metrics to `results/E2/e2_calibration_metrics.json`.

4. **Epistemic Uncertainty Estimation (`src/asg/perception/uncertainty.py`)**:
   - Implemented Test-Time Augmentation (TTA) with coordinate inversion on horizontal flips.
   - Replaced legacy heuristic $\sigma = 1 - \max C$ with cross-view score variance.
   - Measured Pearson correlation with prediction error ($r = 0.0214$).

5. **Tables and Visualizations (`src/asg/eval/tables.py`, `src/asg/eval/plots.py`)**:
   - Formatted Markdown and LaTeX tables: `results/E2/table_e2_calibration.md`.
   - Generated 300 DPI PNG + vector PDF figures:
     - `results/E2/fig_e2_calibration_metrics.png` & `.pdf`
     - `results/E2/fig_e2_noise_degradation.png` & `.pdf`

---

## 2. What Was Measured (Experiment E2)

All numbers are logged in `results/E2/e2_calibration_metrics.json`:

### Historical Probability Calibration Comparison on Old Test Split (261 Detections)
| Method | ECE (15 Fixed Bins) | Brier Score (MSE) | Negative Log-Likelihood (NLL) | Outcome |
|---|---|---|---|---|
| **Raw (Uncalibrated YOLO26n)** | 0.0389 | 0.1489 | 0.4725 | Baseline |
| **Platt (deployed)** | 0.1462 | 0.1700 | 0.5269 | Historical comparison; worse than raw on this old test split |
| **Isotonic (comparison only)** | **0.0251** | **0.1477** | **0.4691** | Lower historical test metrics, but not serialized or used at inference |

### Historical Sensor Noise Degradation Table (`data/calibration/detector_noise_tables.json`)
| Noise $\sigma$ | Detections Emitted | Sensitivity $s(\sigma)$ | False Alarm Rate (per cell) | Notes |
|---|---|---|---|---|
| **$\sigma = 0.0$** | 261 | **0.0883** | **0.00986** | Baseline clean thermal imagery |
| **$\sigma = 0.1$** | 0 | 0.0000 | 0.00000 | No predicted boxes; calibration metrics undefined |
| **$\sigma = 0.2$** | 0 | 0.0000 | 0.00000 | No predicted boxes; calibration metrics undefined |
| **$\sigma = 0.3$** | 0 | 0.0000 | 0.00000 | No predicted boxes; calibration metrics undefined |
| **$\sigma = 0.4$** | 1 | 0.0000 | 0.00005 | Sporadic noise false alarm |
| **$\sigma = 0.5$** | 2 | 0.0000 | 0.00009 | Sporadic noise false alarms |

**Interpretation limit:** This historical run observed zero predicted boxes at $\sigma=0.1, 0.2, 0.3$. It does not establish the claimed pixel-SNR mechanism, and calibration metrics at those levels are undefined. At $\sigma=0.4$ and $0.5$, only one and two boxes were observed, so their calibration summaries are unstable. Repeat the sweep on the corrected split before drawing current conclusions.

---

## 3. Verification Gate Results (`/verify`)
- `ruff check src/ tests/`: **0 errors**
- `ruff format --check src/ tests/`: **26 files formatted cleanly**
- `mypy src/asg/`: **Clean (22 source files verified)**
- `pytest tests/`: **13 passed in 3.48s**
- `python -m asg.data.leakage_check`: **PASSED (0 overlap)**
- `legacy/` directory: **Byte-identical (12/12 files SHA-256 verified)**

---

## 4. Artifacts Produced in Phase 2
- `src/asg/perception/calibration.py`
- `src/asg/perception/uncertainty.py`
- `tests/unit/test_matching.py` (7 unit tests)
- `data/calibration/detector_noise_tables.json` (SHA-256: `de0d2002b6f7`)
- `results/E2/e2_calibration_metrics.json`
- `results/E2/table_e2_calibration.md`
- `results/E2/fig_e2_calibration_metrics.png` & `.pdf`
- `results/E2/fig_e2_noise_degradation.png` & `.pdf`
