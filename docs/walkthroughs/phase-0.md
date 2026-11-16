# Phase 0 Walkthrough: Freeze, Reproduce, Restructure

**Date:** 2026-10-20  
**Status:** Completed & Verified  

---

## 1. What Was Done

1. **Freezing Legacy Code (`legacy/`)**:
   - Created `legacy/` directory and copied all 12 original prototype scripts:
     `ablation_study.py`, `advanced_game_solver.py`, `app.py`, `benchmark.py`, `deploy_stream.py`, `game_solver.py`, `inference.py`, `perception_game_loop.py`, `sanity_check.py`, `temporal_sim.py`, `train.py`, `visualize_heatmap.py`.
   - Verified that every file in `legacy/` has an identical SHA256 checksum to its original.
   - Ensured zero modifications to `legacy/`.

2. **Package Skeleton (`src/asg/`)**:
   - Structured the package hierarchy under `src/asg/`:
     - `data/`: Dataset parsing, sequence-level splits, leakage validation.
     - `perception/`: Detection inference, probability calibration, uncertainty quantification, ONNX export.
     - `belief/`: Spatial grid mapping, legacy decay, Bayesian spatial belief filter.
     - `game/`: Payoff models, SSE LP (HiGHS), ORIGAMI, SUQR, patrol sampling.
     - `sim/`: Gymnasium simulation environment, adversary models, synthetic reserve generation.
     - `eval/`: Metrics, statistical testing (bootstrap CIs, paired Wilcoxon, Holm correction), plotting.
     - `serve/`: FastAPI service, video streaming adapter, dashboard.
     - `utils/`: `seed.py` (reproducibility), `logging.py` (structured logging), `timing.py` (latency timer), `config.py` (pathlib path resolution).

3. **Tooling & Configuration Setup**:
   - `pyproject.toml`: Defined package dependencies, optional dependencies (`dev`, `serve`), ruff configuration, mypy strict type-checking configuration for `game/` and `belief/`, and pytest configuration.
   - `configs/`: Set up Hydra hierarchical YAML configuration:
     `config.yaml`, `data/birdsai.yaml`, `detector/yolo26.yaml`, `calib/platt.yaml`, `belief/bayes.yaml`, `game/sse.yaml`, `sim/synthetic.yaml`, `experiment/default.yaml`.
   - `Makefile`: Configured targets: `setup`, `test`, `lint`, `type`, `data`, `train`, `calibrate`, `sim`, `experiments`, `figures`, `reproduce`, `docs`, `clean`.
   - `.gitignore` & `.pre-commit-config.yaml`: Safeguards against committing secrets, large files, dataset, caches, or virtual environments.
   - Minimal CI workflow: `.github/workflows/ci.yml`.

4. **Environment Audit**:
   - Detected host hardware: NVIDIA GeForce RTX 5070 Laptop GPU (8151 MiB VRAM), Driver 610.88, CUDA 13.3 support.
   - Documented environment status in `docs/environment_record.txt`.

5. **Legacy Pipeline Reproduction & Characterization Testing**:
   - Executed the legacy pipeline end-to-end and captured logs to `results/legacy_reproduction/`.
   - Produced `docs/legacy_reproduction.md` auditing all legacy claims.
   - Implemented characterization tests in `tests/unit/test_legacy_characterization.py` pinning:
     - Uniform risk yields uniform allocation ($0.04$ per cell).
     - Target cell risk $0.2186$ vs $0.0425$ yields $20.9\%$ vs $3.3\%$ allocation.
     - Exponential decay formula $R(t) = \min(1, \gamma R(t-1) + \text{conf})$ with $\gamma = 0.85$.
     - Uncertainty-discounted game risk scaling.
   - All 4 characterization tests pass cleanly.

---

## 2. What Was Measured & Audited

| Legacy Claim | Audit Verdict | Evidence / Log File | Notes |
|---|---|---|---|
| Target cell allocation $20.9\%$, others $3.3\%$ | **REPRODUCED** | `results/legacy_reproduction/temporal_sim.log` | Mathematically verified: $U = (1 - \sum R_i)/25 = -0.009544$, $x_{target} = U + 0.2186 = 0.209$, $x_{other} = 0.033$. |
| Defender utility $U_D \ge 0.73$ at $\sigma=0.50$ vs $0.44$ / $0.55$ | **NOT REPRODUCED (HARDCODED)** | `results/legacy_reproduction/benchmark.log` | Values were hardcoded in `legacy/benchmark.py#L8-L10`. No simulation or sensor noise was evaluated. |
| Temporal decay $\gamma = 0.85$ is optimal | **NOT REPRODUCED (UNSUPPORTED)** | `results/legacy_reproduction/ablation_study.log` | Script merely plotted theoretical decay curves $1.0 \times \gamma^{t-1}$; no game outcomes or utilities were measured. |
| Strong Stackelberg Equilibrium (SSE) LP | **NOT REPRODUCED (MODEL DEFICIENCY)** | `legacy/game_solver.py` | Maximizes $U \le x_i - R_i$; lacks attacker payoffs, follower best response, and incentive constraints. |

---

## 3. Verification Commands & Test Results

```powershell
# 1. Lint and Format Check
ruff check src/ tests/
ruff format --check src/ tests/
# Output: All checks passed! 15 files already formatted.

# 2. Type Checking
mypy src/asg/
# Output: Success: no issues found in 13 source files.

# 3. Test Suite
pytest tests/
# Output: 4 passed in 3.33s.
```

---

## 4. Deviations from the Spec
- **Git commands skipped**: In accordance with user instructions, no git commands or repository initialization were executed. All modified and created files are cataloged in this report and `CHANGELOG.md`.
- **PyTorch CUDA upgrade deferred**: PyTorch CPU build is currently retained to avoid downloading >1 GB unprompted (Rule 5). The RTX 5070 Laptop GPU is verified and ready for CUDA PyTorch installation in Phase 1 with user approval.

---

## 5. Open Questions & Decisions for Phase 1
- **PyTorch CUDA Build Installation**: Phase 1 detector training requires installing the CUDA PyTorch package (~2.5 GB download).
- **SPEC §11 Confirmations**:
  - D1: Grid size default $10\times10$ (confirmed default)
  - D2: Resources $m=5$, 2 UAVs, $3\times3$ footprint (confirmed default)
  - D3: Primary attacker model SUQR (confirmed default)
  - D4: Payoff mapping $R_a = v \cdot (\epsilon + (1-\epsilon)b)$ (confirmed default)
  - D8: Repository license: MIT (implemented)

---

## 6. Files Created in Phase 0
- Package skeleton & source code:
  - `src/asg/__init__.py`
  - `src/asg/data/__init__.py`
  - `src/asg/perception/__init__.py`
  - `src/asg/belief/__init__.py`
  - `src/asg/game/__init__.py`
  - `src/asg/sim/__init__.py`
  - `src/asg/eval/__init__.py`
  - `src/asg/serve/__init__.py`
  - `src/asg/utils/__init__.py`
  - `src/asg/utils/seed.py`
  - `src/asg/utils/logging.py`
  - `src/asg/utils/timing.py`
  - `src/asg/utils/config.py`
- Configuration:
  - `configs/config.yaml`
  - `configs/data/birdsai.yaml`
  - `configs/detector/yolo26.yaml`
  - `configs/calib/platt.yaml`
  - `configs/belief/bayes.yaml`
  - `configs/game/sse.yaml`
  - `configs/sim/synthetic.yaml`
  - `configs/experiment/default.yaml`
- Build & Tooling:
  - `pyproject.toml`
  - `Makefile`
  - `.gitignore`
  - `.pre-commit-config.yaml`
  - `.github/workflows/ci.yml`
  - `LICENSE`
  - `README.md`
  - `CHANGELOG.md`
- Tests:
  - `tests/__init__.py`
  - `tests/unit/test_legacy_characterization.py`
- Documentation & Reproduction:
  - `docs/legacy_reproduction.md`
  - `docs/environment_record.txt`
  - `docs/references_to_verify.md`
  - `docs/walkthroughs/phase-0.md`
  - `results/legacy_reproduction/` (5 log files)
