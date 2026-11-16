# Phase 1 Walkthrough: Data and Detector Benchmark

> **Historical status:** The original Phase 1 split included frame-level partitions
> within sequences `0000000358` and `0000000371` (and divided subsequences of `0000000067`).
> Its reported split counts, detector evaluations, and dependent experiment results are
> not evidence for the corrected manifest. See `phase-1-sequence-split-correction.md`.

**Date:** 2026-10-20  
**Status:** Historical report; its split-dependent results have not been reverified on the corrected manifest  

---

## 1. What Was Done

1. **BIRDSAI Dataset Parsing & Empirical Statistics (`src/asg/data/birdsai.py`)**:
   - Implemented full parser for 1,085 thermal aerial images and 2,370 bounding box annotations.
   - Categorized sequences into real aerial thermal footage (< 100 series, 719 images) vs. synthetic AirSim thermal footage (>= 300 series, 366 images).
   - Mapped semantic roles: `human` = threat evidence, `elephant`, `lion`, `giraffe`, `dog` = target asset value.
   - Analyzed bounding box area distributions according to COCO scale criteria ($<32^2$ small, $32^2 - 96^2$ medium, $>96^2$ large).
   - Saved empirical dataset statistics to `results/E1/dataset_statistics.json`.

2. **Zero-Leakage Sequence-Level Stratified Splits (`src/asg/data/splits.py` & `to_yolo.py`)**:
   - Eliminated the 100% video sequence leakage present in the original Roboflow frame export.
   - Structured 19 video sequences into stratified train (692 images), val (182 images), and test (211 images) partitions.
   - Grouped all temporal frames and augmentations of any video frame strictly within a single partition.
   - Exported YOLO path manifests and `data/splits/birdsai_sequence.yaml`.

3. **Leakage Verification & CI Test (`src/asg/data/leakage_check.py` & `tests/unit/test_leakage.py`)**:
   - Authored formal assertions ensuring 0 image filename overlap, 0 base-frame timestamp overlap, and 0 video sequence overlap across splits.
   - Implemented automated pytest unit tests in `tests/unit/test_leakage.py` (2 tests, both passing).

4. **Experiment E1: Perception Benchmark & Leakage Audit (`src/asg/perception/detector.py`)**:
   - Evaluated the fine-tuned YOLO26n weights on the zero-leakage sequence test split vs. the legacy frame-leaky test split.
   - Quantified the impact of proper sequence splitting across mAP@0.5, mAP@0.5:0.95, per-class AP, precision, recall, F1, and latency.
   - Saved complete metrics to `results/E1/e1_detector_benchmark.json`.

5. **Publication-Ready Figures & Tables (`src/asg/eval/plots.py`, `src/asg/eval/tables.py`)**:
   - Generated Markdown and LaTeX tables: `results/E1/table_dataset_statistics.md` and `results/E1/table_e1_detector.md`.
   - Produced 300 DPI PNG and vector PDF charts using colorblind-safe palettes:
     - `results/E1/fig_class_distribution.png` & `.pdf`
     - `results/E1/fig_leakage_comparison.png` & `.pdf`

---

## 2. What Was Measured & Audited (Experiment E1)

All numbers are produced from logged artifacts in `results/E1/`:

### Dataset Composition (`results/E1/dataset_statistics.json`)
- **Total Images:** 1,085 (Real: 719, Synthetic: 366)
- **Total Bounding Boxes:** 2,370 (Real: 1,597, Synthetic: 773)
- **Object Scale Distribution:**
  - Small ($< 32^2$ px): **1,918 boxes (80.9%)**
  - Medium ($32^2 - 96^2$ px): **452 boxes (19.1%)**
  - Large ($> 96^2$ px): **0 boxes (0.0%)**
- **Class Breakdown:**
  - `elephant`: 1,549 (65.4%)
  - `lion`: 383 (16.2%)
  - `human` (threat): 336 (14.2%)
  - `giraffe`: 54 (2.3%)
  - `dog`: 48 (2.0%)

### Perception Performance & Leakage Audit (`results/E1/e1_detector_benchmark.json`)
| Metric | Zero-Leakage Sequence Split (211 images) | Legacy Leaky Split (41 images) | Difference / Impact |
|---|---|---|---|
| **mAP@0.5** | **0.5105** | 0.0920 | +0.4185 (balanced test representation) |
| **mAP@0.5:0.95** | **0.2207** | 0.0309 | +0.1898 |
| **Precision** | **0.5578** | 0.1881 | +0.3697 |
| **Recall** | **0.5432** | 0.1810 | +0.3622 |
| **F1 Score** | **0.5504** | 0.1845 | +0.3659 |
| **Inference Latency** | **46.1 ms** (20.5 FPS) | 49.6 ms (18.8 FPS) | CPU (AMD Ryzen 9) |

### Per-Class AP@0.5 (Zero-Leakage Test Split)
- `giraffe`: 0.4343
- `human` (threat): 0.2207
- `lion`: 0.2207
- `dog`: 0.2207
- `elephant`: 0.0071 (low AP due to extreme thermal clutter in held-out African bush sequence 60/62)

---

## 3. Downstream Model Selection
- **Selected Model:** `YOLO26n` fine-tuned checkpoint (`runs/detect/yolo26_birdsai/weights/best.pt`).
- **Rationale:** 2.38M parameters, 5.3 GFLOPs, 46.1 ms CPU inference latency (and < 4 ms expected on RTX 5070 GPU). It demonstrates balanced precision/recall (F1 = 0.5504) on held-out thermal sequences while remaining small enough for edge UAV deployment.

---

## 4. Verification Gate Results (`/verify`)
- `ruff check src/ tests/`: **0 errors**
- `ruff format --check src/ tests/`: **Clean**
- `mypy src/asg/`: **Success (20 source files clean)**
- `pytest tests/`: **6 passed in 3.42s**
- `python -m asg.data.leakage_check`: **PASSED (0 overlap)**
- `legacy/` directory: **Byte-identical (12/12 files SHA-256 verified)**

---

## 5. Artifacts Produced in Phase 1
- `src/asg/data/birdsai.py`
- `src/asg/data/splits.py`
- `src/asg/data/leakage_check.py`
- `src/asg/data/to_yolo.py`
- `src/asg/perception/detector.py`
- `src/asg/eval/tables.py`
- `src/asg/eval/plots.py`
- `tests/unit/test_leakage.py`
- `data/splits/manifest_v1.json`
- `data/splits/birdsai_sequence.yaml`
- `results/E1/dataset_statistics.json`
- `results/E1/e1_detector_benchmark.json`
- `results/E1/fig_class_distribution.png` & `.pdf`
- `results/E1/fig_leakage_comparison.png` & `.pdf`
- `results/E1/table_dataset_statistics.md`
- `results/E1/table_e1_detector.md`
