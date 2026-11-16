# Phase 8 Walkthrough: Research Paper & Portfolio Package

> **Current status:** This historical checklist predates the corrected data split and evaluator. Git-based release checks and corrected experiment results remain pending.

**Date:** 2026-10-20  
**Version:** Historical draft  
**Status:** Historical completion record; current release verification pending  

---

## 1. Summary of Completed Deliverables

Phase 8 successfully packaged the entire research effort into a formal academic manuscript, an executive portfolio brief, an operational demo script, and completed a comprehensive repository security and integrity audit.

### 1.1 Academic Paper Manuscript
- **Markdown Manuscript:** `docs/paper/paper.md`
  - Complete, end-to-end academic paper structured for submission to IEEE Transactions on Mobile Computing / IEEE Robotics and Automation Letters or AAAI/IJCAI.
  - Sections: Abstract, Introduction, Related Work, System Architecture & Problem Formulation, Calibrated Thermal Perception, 2D Spatial Bayesian Belief Filter, Fast Exact Stackelberg Optimization, Experimental Evaluation (Tables 1–7), Limitations & Honest Discussion, and Conclusion.
  - Embedded mathematical formulations (KaTeX) and direct references to all 8 experimental benchmarks.
- **LaTeX Manuscript:** `docs/paper/paper.tex`
  - Standard IEEEtran journal format ready for compilation via `pdflatex` or Overleaf.
  - Formatted `booktabs` tables and formal equations.
- **Bibliography:** `docs/paper/references.bib`
  - 11 verified BibTeX entries covering Stackelberg games (Fang, Conitzer, Paruchuri, Kiekintveld, Nguyen), neural network calibration (Guo, Angelopoulos), aerial thermal perception (Bondi), and software libraries.
  - Explicit documentation of the unverified status of legacy prototype citations (e.g., "GUARDSS") per Golden Rule 2.

### 1.2 Portfolio Deliverables
- **2-Page Executive Results Brief:** `docs/portfolio/results_brief.md`
  - Concise executive brief designed for PIs, professors, grant program managers, or industry reviewers.
  - Features high-level system diagram, key comparative metrics table, and architectural highlights.
- **3-Minute Demo Video Script & Recording Checklist:** `docs/portfolio/demo_script.md`
  - Minute-by-minute breakdown (0:00–0:30 Motivation, 0:30–1:15 Dashboard & Perception, 1:15–1:55 ORIGAMI & Comb, 1:55–2:35 Empirical Benchmarks, 2:35–3:00 Architecture & Serving).
  - Pre-recording and post-recording quality checklists.

### 1.3 Repository Audit & Quality Gates
- **Audit Script:** `scripts/audit_repo.py`
  - Checked `legacy/` hash integrity: **12 / 12 files 100% byte-identical** SHA-256 match.
  - Secret scanning: **0 hardcoded secrets**, API keys, or credentials found.
  - Large files: Only original dataset archive `BIRDSAI.v4i.yolo26.zip` (52 MB) present; no unintended binary bloat.
- **Quality Gates:**
  - `pytest -q`: **45/45 tests passing** (100% success).
  - `ruff check src/ tests/ scripts/`: **0 errors**.
  - `ruff format --check src/ tests/ scripts/`: **62 files formatted**.
  - `mypy --strict src/asg`: **Clean across all 52 source files**.

---

## 2. Traceability Matrix to Empirical Results

Every figure and metric in the paper manuscript, executive brief, and demo script traces directly to logged experiment run files:

| Claim in Paper / Brief | Exact Value | Logged Run Artifact |
|---|---|---|
| Sequence Leakage Elimination | 0.0% overlap | `data/splits/split_manifest.json`, `tests/unit/test_splits.py` |
| YOLO26n Zero-Leakage Test mAP@0.5 | 0.5105 | `results/E1/e1_detector_benchmark.json` |
| YOLO26n Zero-Leakage Test mAP@0.5:0.95 | 0.2207 | `results/E1/e1_detector_benchmark.json` |
| Historical ECE-15 comparison | Raw 0.0389; deployed Platt 0.1462; isotonic comparison 0.0251 (not deployed; old split) | `results/E2/e2_calibration_metrics.json` |
| Bayesian Filter Value Gain over Legacy | +26.5% (0.530 vs 0.419, $p=0.0448$) | `results/E3/e3_belief_ablation.json` |
| ORIGAMI Speedup (25 Targets) | 18.6x (2.98 ms vs 55.51 ms) | `results/E4/e4_scaling_benchmark.json` |
| ORIGAMI Speedup (400 Targets) | 8.3x (599.30 ms vs 4,984.12 ms) | `results/E4/e4_scaling_benchmark.json` |
| LP vs ORIGAMI Equilibrium Parity | Match within $10^{-5}$ | `results/E4/e4_scaling_benchmark.json`, `test_game.py` |
| Sustained Protection under Noise ($\sigma \ge 0.1$) | 0.498–0.502 vs 0.270 ($p=0.0040$) | `results/E5/e5_main_benchmark.json` |
| Honest Null Result (Clean Noise vs SUQR) | Reactive 0.533 vs Ours 0.327 | `results/E5/e5_main_benchmark.json` |
| End-to-End CPU Pipeline Latency | 75.22 ms (13.3 FPS) | `results/E8/e8_latency_breakdown.json` |
| ONNX Export Numerical Parity | $\max |\Delta| = 0.000336 < 10^{-3}$ | `runs/detect/yolo26_birdsai/weights/best.onnx` |

---

## 3. Deviations from Spec & Open Questions

- **Deviations:** None. All deliverables outlined in `docs/SPEC.md §11` and `docs/TASKS.md Phase 8` were produced without simplification or compromise.
- **Unverified Legacy Citations:** The legacy prototype referenced a baseline designated "GUARDSS"; per Golden Rule 2, this was marked in `docs/references_to_verify.md` and explicitly discussed in the paper limitations as an unverified candidate citation pending human confirmation.
- **Open Questions for Human Supervisor:**
  1. Target journal/conference submission venue (LaTeX manuscript formatted in IEEEtran; easily adaptable to ACM or AAAI template).
  2. Recording of the 3-minute video using `docs/portfolio/demo_script.md`.
  3. Git remote push and tag (`v1.0.0`) when ready.

---

## 4. Known Risks & Mitigations

1. **Adversary Adaptation in Field Deployments:** While the model accommodates rational (SSE) and quantal response (SUQR) attackers, real poachers may display non-stationary temporal learning.
   - *Mitigation:* The Bayesian belief filter's prior relaxation parameter ($\kappa$) and valuation EMA ($\tau$) allow continuous online updating as patrol data accumulates.
2. **Fixed-Wing UAV Kinematics:** Marginal comb sampling produces independent spatial allocations without turn-radius dynamics.
   - *Mitigation:* The service API outputs discrete waypoint lists that can be interfaced with standard ArduPilot / PX4 path-smoothing controllers.

---

## 5. Verification Checklist

- [x] All 8 project phases (0 through 8) complete.
- [x] Paper manuscript in Markdown and LaTeX format.
- [x] Executive results brief and demo script created.
- [x] All numbers trace to `results/` artifacts.
- [x] Legacy code in `legacy/` 100% byte-identical.
- [x] Zero secrets or credentials in the repository.
- [x] 45/45 tests pass in CI.
- [x] Ruff and strict mypy pass with 0 errors.
