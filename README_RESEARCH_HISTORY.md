> Historical research material. Use [current verified status](docs/PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# Agentic Security Game (`asg`)

> **Semester 3 DSA delivery:** Start with [DSA_START_HERE.md](DSA_START_HERE.md).
> Run `python scripts/run_semester_demo.py` and open http://127.0.0.1:8765.
> This course demo needs only Python's standard library and demonstrates BFS,
> adjacency lists, heaps, hashing and greedy patrol assignment. The research
> roadmap below is deferred for the current submission.
### Calibrated Perception-to-Patrol Planning for Green Security Games

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31011/)

The **Agentic Security Game (`asg`)** is a research codebase for studying anti-poaching patrol planning with thermal perception and security games:
1. **Calibrated Aerial Thermal Perception:** Fine-tuned YOLO26n on BIRDSAI thermal video. The bundled subset's corrected split is 748/170/167 images (train/val/test); see the logged [data audit](docs/DATA_PROVENANCE.md). Approved official real-data acquisition is expanding human-class coverage. Historical detector performance requires reevaluation.
2. **2D Spatial Bayesian Belief Filter:** Spatial diffusion ($\lambda$), prior relaxation ($\kappa$), calibrated log-odds likelihood updates, negative evidence discounting, and wildlife valuation EMA.
3. **Game-Theoretic Decision Core:** Exact Multi-LP Strong Stackelberg Equilibrium (SSE via HiGHS), ORIGAMI, and bounded-rational SUQR via projected gradient descent on a capped simplex.
4. **Marginal-Preserving Patrol Realization:** Multi-asset randomized comb sampler with $\mathbb{E}[A_i] = x_i$ and $\|A\|_1 \le \lceil m \rceil$; fractional budgets can realize either adjacent integer patrol count.
5. **Gymnasium Grid-Coverage Simulator (`GreenSecurityEnv`):** Empirical sensor noise tables, drifting wildlife fields, Poisson intruder arrivals, and a baseline suite. The primary evaluator models cell coverage, not feasible UAV routes; see [`docs/limitations.md`](docs/limitations.md).
6. **Serving & Dashboard Components:** FastAPI endpoints, a Streamlit dashboard, ONNX export code, and Docker configuration are included; operational readiness has not been established.

> **Evidence status:** The human-approved [reduced Phase 1 report](docs/PHASE1_RESULTS.md) evaluates three YOLO26n/640 seeds on curated official real data. Held-out accuracy is poor; model-family/resolution comparisons were omitted. Fresh calibration and simulator results remain pending; historical figures elsewhere are not current benchmark evidence.

See [the current project status](docs/PROJECT_STATUS.md) for verified changes,
confirmed research settings, and outstanding acceptance criteria.

Detector training preparation is documented in [the training guide](docs/TRAINING.md).
The runner defaults to a dry run and requires explicit settings and provenance.
The human authorized hashed source snapshots while leaving Git setup deferred.

---

## 🏗️ System Architecture

```text
Thermal Camera Feed ──> [Detector: YOLO26n / ONNX] ──> Bounding boxes + raw scores
                             │
                     [Persisted Platt score transform] ──> Transformed confidence score per detection
                             │
                  [Grid Discretization: GridSpec] ──> Fractional area cell overlaps
                             │
          [2D Bayesian Belief Filter (Diffusion + Odds)] ──> Threat belief b_i(t), Animal value v_i(t)
                             │
            [Payoffs Matrix Builder (SPEC §7.1)] ──> Defender (R_d, P_d) & Attacker (R_a, P_a)
                             │
            [Stackelberg Solver: ORIGAMI / SUQR] ──> Continuous mixed coverage x in [0, 1]^N
                             │
             [Action Sampler: Comb Sampling] ──> Realised patrol cells A in {0, 1}^N
                             │
                   ┌─────────┴─────────┐
                   ▼                   ▼
       [FastAPI Microservice]   [Streamlit Dashboard]
```

---

## ⚡ Quickstart

### 1. Environment Setup
```powershell
# Run from the project folder

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install core and serving dependencies
pip install -e .[dev,serve]
```

### 2. Run Verification & Quality Gates
```powershell
# Run the CPU test suite
pytest tests/

# Linter and formatting check
ruff check src/ tests/
ruff format --check src/ tests/

# Strict type checking on core packages
mypy src/asg/
```

### 3. Launch Surveillance Dashboard
```powershell
streamlit run src/asg/serve/dashboard.py
```
Open [http://localhost:8501](http://localhost:8501) for qualitative image-plane perception and a synthetic reserve demo. Thermal frames require local detector weights, the sequence manifest, dataset images, and calibration artifacts. Missing perception artifacts leave the forest tab available. The browser animation is an independent illustration, separate from the Python benchmark.

### 4. Launch FastAPI REST Service
```powershell
uvicorn asg.serve.api:app --host 0.0.0.0 --port 8000
```
- Interactive Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Endpoints:
  - `GET /health`: Service health and model status
  - `POST /frame`: Frame detection, probability calibration, and belief update
  - `GET /belief`: Current 2D threat belief and animal valuation arrays
  - `POST /plan`: Solve security game and sample discrete patrol waypoints
  - `POST /reset`: Reset spatial belief filter

### 5. Docker Deployment
```bash
docker compose up --build
```

The default image does not bundle model weights. `/health` reports `degraded` until weights are mounted and `ASG_MODEL_WEIGHTS` points to the mounted file. See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for the example Compose override. Container execution has not yet been verified on a clean clone.

---

## 📊 Empirical Benchmarks Summary

> **Status:** The detector results below predate the corrected whole-sequence split; simulator results predate the corrected marginal-coverage evaluator; and E6 dropped its Variant A flag. Treat those figures as historical pending reruns. The isolated solver benchmark is not affected by these specific corrections.

Current detector evidence is documented in [the reduced Phase 1 report](docs/PHASE1_RESULTS.md).
Historical research reports reference local, excluded `results/` artifacts; the source
upload does not include those logs and does not independently substantiate their numbers.
Fresh calibration and planning comparisons: **TODO: not yet measured**.
See [limitations](docs/limitations.md) before interpreting any historical claims.

---

## 📚 Project Documentation

- **[System Specification & Mathematics](docs/SPEC.md)**: Payoffs, Bayesian log-odds equations, ORIGAMI, and SUQR autograd.
- **[Task Plan & Acceptance Gates](docs/TASKS.md)**: Phased delivery milestones.
- **[Results Summary & Findings](docs/results_summary.md)**: Full empirical report with statistical hypothesis tests.
- **[Model Card](docs/model_card.md)**: Formal Hugging Face / Google model documentation.
- **[Limitations & Failure Modes](docs/limitations.md)**: Technical limitations and operational boundaries.
- **[Walkthrough Archive](docs/walkthroughs/)**: Phase-by-phase audit walkthroughs.

---

## 📜 Citation

```bibtex
@software{asg2026,
  title = {Agentic Security Game (ASG): Calibrated Aerial Thermal Perception and Stackelberg Security Games for Anti-Poaching UAV Patrols},
  author = {ASG Research Team},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/nithin05052007/agentic-security-game}
}
```

For source upload scope, local verification and remaining limitations, see the
[GitHub preparation checklist](docs/GITHUB_UPLOAD.md).
