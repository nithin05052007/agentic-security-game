# Agentic Security Game (ASG) — Master Codex Handoff & Architecture Report

> **Target Audience:** Incoming Autonomous AI Agent / ChatGPT Codex / Human Principal Engineer  
> **Repository:** `agentic-security-game` (Package: `asg`)  
> **Environment:** Windows 10/11, PowerShell, Python 3.10 (virtual environment: `venv\`)  
> **Codebase Status:** Stage F6 Freeze — Audited, 110/110 Pytest Passing, Mypy Strict Compliant, 12/12 Legacy Characterization Pinned.

> **Status correction:** The figures above describe the historical freeze, not a current verification. The whole-sequence split and simulator evaluator were corrected later, and E6 had a payoff-variant wiring defect. Detector-dependent and simulator-derived results in this report are historical pending reruns. The primary `GreenSecurityEnv` remains an abstract grid-coverage evaluator; its scripted UAV orbit is for sensor footprints and is not coupled to patrol assignments.

---

## 1. Executive Summary & Mission

The **Agentic Security Game (ASG)** is a research codebase for anti-poaching patrol planning. Its current implementation includes:
1. **Thermal Computer Vision:** A fine-tuned YOLO detector trained on BIRDSAI. Inference currently loads the persisted Platt score calibrator; the historical E2 comparison does not establish that this deployed calibrator improves calibration, and all E2 metrics require rerunning on the corrected split.
2. **Game-Theoretic Patrol Planning:** Stackelberg security-game solvers, including **ORIGAMI**, compute randomized cell coverage under the specified payoff and resource assumptions. The name is used without an unverified acronym expansion.
3. **Grid-Coverage Simulation:** A Gymnasium environment (`GreenSecurityEnv`) with Poisson poacher arrivals, moving wildlife values, and sampled cell patrols. The primary evaluator is an abstract cell-coverage model: UAV motion, battery, terrain, and route feasibility are not coupled to patrol actions. A separate path-planning extension exists but is not integrated into the primary evaluator.
4. **Interactive UI:** A dual-tab Streamlit dashboard (`src/asg/serve/dashboard.py`) and an embedded HTML5 Canvas illustration (`src/asg/serve/static/forest_simulator.html`) support qualitative exploration. Browser frame rate has not been measured. Its unseeded animation is separate from the Python solver and benchmark.

---

## 2. Non-Negotiable Core Principles (The "Golden Rules")

Any AI agent modifying or reading this codebase must strictly observe the following rules:

1. **Zero Fabrication:** Never invent numbers, benchmark scores, dataset statistics, or citations. Every claim, table entry, or metric must trace back to a logged JSON file in `results/` or an explicit test in `tests/`. If an unmeasured metric is requested, report `TODO: not yet measured`.
2. **Preserve `legacy/` Byte Identity:** The `legacy/` directory contains the original research prototype. **Never edit, rename, or touch any file inside `legacy/`**. All new implementations live in `src/asg/`. Characterization tests in `tests/unit/test_legacy_characterization.py` ensure 100% SHA-256 byte-level reproduction.
3. **Report Negative Results Honestly:** When an experimental hypothesis fails, report it directly. For example, in our simulation benchmark, real-time thermal camera sightings did not outperform static ecological animal priors due to rapid poacher transit times (Pre-registered Decision Outcome **O3**). Do not obscure this.
4. **Platform & Path Conventions:** Always use `pathlib.Path` via `asg.utils.config.get_repo_root()`. Never hardcode `D:\` or absolute Windows paths in library code.
5. **Determinism & Seeds:** Every stochastic process accepts a `numpy.random.Generator` or an integer seed via `asg.utils.seed.set_seed()`.

---

## 3. High-Level Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Perception ["1. Thermal Computer Vision"]
        A["Aerial Thermal IR Video / Stream"] --> B["Fine-Tuned YOLO (BIRDSAI)"]
        B --> C["Raw Detection Bounding Boxes & Logits"]
        C --> D["Persisted Platt score calibrator"]
        D --> E["Calibrated Probabilities P(Threat), P(Wildlife)"]
    end

    subgraph Belief ["2. Spatial Belief & Mapping"]
        E --> F["Grid Discretization (GridSpec)"]
        F --> G["Bayesian Spatial Belief Filter"]
        G --> H["Belief Distribution & Ecological Priors"]
    end

    subgraph GameTheory ["3. Game-Theoretic Planning"]
        H --> I["Payoff Matrix Construction"]
        I --> J["ORIGAMI Stackelberg Solver"]
        J --> K["Optimal Marginal Coverage c*(t)"]
        K --> L["Comb Patrol Action Sampling"]
    end

    subgraph Simulation ["4. Execution & Closed-Loop Sim"]
        L --> M["Abstract Realized Patrol Cells"]
        M --> N["GreenSecurityEnv (Gym Environment)"]
        N --> O["Interceptions, Attacks & Protection Metrics"]
        O --> G
    end
```

---

## 4. Directory Structure & File Map

```text
agentic-security-game/
├── configs/                       # Hydra configuration files
│   └── default.yaml               # Master pipeline configuration
├── data/                          # Datasets and sequence splits
│   ├── splits/                    # Sequence-isolated BIRDSAI splits (test.txt, val.txt, train.txt)
│   └── birdsai/                   # Thermal aerial benchmark sequences
├── docs/                          # Comprehensive technical documentation & scientific papers
│   ├── SPEC.md                    # Core mathematical specification & algorithms
│   ├── TASKS.md                   # Phased engineering execution plan
│   ├── FINAL_AUDIT.md             # Claim-to-evidence matrix & formal verification
│   ├── decision.md                # Pre-registered experimental decision rule (Outcome O3)
│   ├── performance.md             # End-to-end CPU latency and memory profiling
│   └── paper/                     # LaTeX and Markdown academic publication draft
├── legacy/                        # PRESERVED: Untouched original research prototype (Do Not Edit)
├── results/                       # Empirical experiment outputs, metrics, and logs
│   ├── E1/                        # Detector benchmarks (mAP, Precision, Recall)
│   ├── E2/                        # Platt calibration metrics & ECE calculations
│   ├── E3/                        # Spatial belief ablation evaluations
│   ├── E4/                        # ORIGAMI vs Multi-LP mathematical scaling benchmark
│   └── F1_decisive/               # 100-seed decisive benchmark logs and Wilcoxon tests
├── runs/                          # Model weights and artifacts
│   └── detect/yolo26_birdsai/     # Fine-tuned weights (best.pt)
├── src/asg/                       # Main research library package
│   ├── __init__.py                # Package version definition
│   ├── perception/                # Vision and calibration modules
│   │   ├── detector.py            # YOLO26 inference wrapper
│   │   ├── calibration.py         # Platt score calibration and metrics
│   │   ├── metrics.py             # ECE (Expected Calibration Error) and reliability diagrams
│   │   └── export_onnx.py         # ONNX model export and numerical parity verification
│   ├── belief/                    # Spatial mapping and state estimation
│   │   ├── grid_mapping.py        # GridSpec bounding-box to cell mapping
│   │   ├── bayes_filter.py        # Bayesian spatial recursive belief updater
│   │   └── observation_model.py   # Sensor observation likelihood models
│   ├── game/                      # Game theory and mathematical optimization
│   │   ├── origami.py             # ORIGAMI Stackelberg equilibrium solver
│   │   ├── lp_solver.py           # Multi-LP Stackelberg benchmark baseline
│   │   ├── payoffs.py             # Payoff matrix generator (Variant A vs Main)
│   │   ├── sampling.py            # Comb patrol sampling (Marginal to discrete actions)
│   │   ├── suqr.py                # Bounded-rationality SUQR human attacker model
│   │   └── robust_game.py         # Minimax interval-payoff uncertainty LP
│   ├── sim/                       # Simulation and reinforcement learning
│   │   ├── env.py                 # GreenSecurityEnv (Gym-compliant multi-agent env)
│   │   ├── entities.py            # Target, Poacher, UAV entity state classes
│   │   ├── path_planning.py       # Kinematic path planner with velocity & battery constraints
│   │   └── baselines/             # Comparative defender strategies (B0 to B9)
│   │       ├── b0_uniform.py      # Uniform random patrol
│   │       ├── b1_paws_static.py  # Static Stackelberg equilibrium
│   │       ├── b2_reactive.py     # Greedy reactive tracking
│   │       ├── b4_ours.py         # ASG Closed-Loop Perception-Planning Agent
│   │       └── b8_value_greedy.py # Static value-greedy patrol
│   ├── serve/                     # Web deployment, APIs, and GUI dashboards
│   │   ├── app.py                 # FastAPI REST API (inference & planning endpoints)
│   │   ├── dashboard.py           # Streamlit dual-tab surveillance & simulation dashboard
│   │   └── static/                # Static frontend assets
│   │       └── forest_simulator.html # Interactive HTML5 Canvas reserve simulator
│   └── utils/                     # Common utilities
│       ├── config.py              # Pathlib repo root and configuration loaders
│       ├── seed.py                # Deterministic random seed management
│       └── logging.py             # Structured logging setup
└── tests/                         # Comprehensive automated test suite
    ├── unit/                      # 110 unit and property tests
    │   ├── test_game_solvers.py   # ORIGAMI vs LP parity verification
    │   ├── test_belief.py         # Bayesian filter conservation tests
    │   ├── test_crn_invariance.py # Common Random Number seed invariance
    │   ├── test_legacy_characterization.py # Pinning legacy behavior
    │   └── test_api.py            # FastAPI endpoint tests
    └── conftest.py                # Pytest fixtures and GPU detection flags
```

---

## 5. Mathematical Formulations & Algorithms

### 5.1. Strong Stackelberg Equilibrium (ORIGAMI Solver)
The defender allocates a patrol budget $k$ across $N$ discrete targets. Each target $i$ has:
- Defender utility when covered: $R_i^d$; when uncovered: $P_i^d$.
- Attacker utility when uncovered: $R_i^a = V_i$; when covered: $P_i^a = -C_i$.

The attacker's expected utility for attacking target $i$ given defender marginal coverage $c_i \in [0, 1]$ is:
$$U_a(i, c_i) = (1 - c_i) R_i^a + c_i P_i^a = V_i - c_i (V_i + C_i)$$

The defender solves for the optimal marginal coverage vector $\mathbf{c}^*$ such that the attacker's maximum expected utility is minimized subject to $\sum_{i=1}^N c_i \le k$:
$$c_i^* = \max\left(0, \min\left(1, \frac{V_i - \theta}{V_i + C_i}\right)\right)$$
where $\theta$ is the optimal indifference threshold computed in $O(N \log N)$ time by `asg.game.origami.solve_origami()`.

### 5.2. Comb Patrol Sampling (Sampling from Marginals)
Given continuous marginal probabilities $c_i^* \in [0, 1]$ summing to $k$, `asg.game.sampling.sample_comb_patrol()` uses Birkhoff-von Neumann decomposition / Comb Sampling to draw a pure discrete allocation $\mathbf{a} \in \{0, 1\}^N$ such that:
$$\mathbb{E}[\mathbf{a}] = \mathbf{c}^*, \quad \sum_{i=1}^N a_i = k$$

### 5.3. Platt Score Calibration
The raw YOLO confidence scores $s_i$ are transformed by a two-parameter logistic map. This is a Platt score calibrator (not temperature scaling on logits):
$$P(y=1 \mid s) = \frac{1}{1 + \exp(-(a s + b))}$$
Fitted via negative log-likelihood on the validation detections. The historical E2 test comparison found Platt ECE-15 was worse than raw scores; isotonic was lower on that test set but is not loaded by the API or planner. Both the comparison and validation split predate the corrected whole-sequence manifest and require rerunning:
$$\text{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

---

## 6. Scientific Audit & Empirical Findings

The complete empirical evidence is documented in `docs/FINAL_AUDIT.md` and supported by logged runs:

| Metric / Evaluation | Result | Evidence File |
| :--- | :--- | :--- |
| **BIRDSAI Split Leakage** | **0.0% sequence overlap** across 33 flight videos | `tests/unit/test_leakage.py` |
| **YOLO Thermal mAP@0.5** | **0.5105** (Precision: 0.5578, Recall: 0.5432) | `results/E1/e1_detector_benchmark.json` |
| **Calibration Error (ECE-15)** | Historical comparison: raw 0.0389, deployed Platt 0.1462, isotonic 0.0251 (not used at inference); corrected-split rerun required | `results/E2/e2_calibration_metrics.json` |
| **ORIGAMI vs Multi-LP Parity** | **Max absolute difference $< 10^{-5}$** across 210 games | `results/E4/e4_scaling_benchmark.json` |
| **ORIGAMI Solve Times** | **2.98 ms** ($N=25$), **599.2 ms** ($N=400$) | `results/E4/e4_scaling_benchmark.json` |
| **ASG vs Uniform Baseline ($B_0$)** | **+32.89%** protected value ($p < 10^{-6}$) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **ASG vs Value-Greedy ($B_8$)** | **+40.95%** protected value ($p < 10^{-6}$) | `results/F1_decisive/f1_decisive_benchmark.json` |
| **Pre-Registered Decision Rule** | **Outcome O3 (Priors Dominate Real-Time Sightings)** | `docs/decision.md`, `docs/FINAL_AUDIT.md` |

### Critical Scientific Nuance: The Perception-Planning Gap
In our benchmark experiments, real-time thermal camera sightings did not beat static ecological priors (`ASG` scored near parity with `A-NoDetect` and `A-Perfect`).  
**Historical interpretation:** These figures came from the pre-correction simulator and are not current evidence. Recompute the comparison with the corrected evaluator before drawing or publishing this conclusion.

---

## 7. Developer & Operational Runbook

### 7.1. Environment Setup & Activation
Always operate inside the existing virtual environment:
```powershell
# Windows PowerShell
Set-Location -Path "d:\agentic-security-game"
.\venv\Scripts\Activate.ps1
```

### 7.2. Running Tests & Linters
```powershell
# 1. Run full unit test suite (All 110 tests must pass in < 45s)
.\venv\Scripts\pytest.exe -q

# 2. Run legacy characterization pin test (ensures legacy/ unchanged)
.\venv\Scripts\pytest.exe tests/unit/test_legacy_characterization.py

# 3. Static Type Checking (Strict compliance across codebase)
.\venv\Scripts\mypy.exe src/asg

# 4. Lint and Code Formatting Check
.\venv\Scripts\ruff.exe check src/asg
.\venv\Scripts\ruff.exe format --check src/asg
```

### 7.3. Launching the Surveillance & Simulation Dashboard
The system includes a dual-tab dashboard featuring both computer vision and interactive simulation. The simulation tab visualizes the abstract grid-coverage model; its patrol assignments are not physical flight paths:
```powershell
# Starts Streamlit server on http://localhost:8501
.\venv\Scripts\streamlit.exe run src/asg/serve/dashboard.py --server.port 8501
```
- **Tab 1: 🎯 Deep Thermal Perception:** Streams pre-recorded BIRDSAI aerial thermal video with calibrated detections or switches to laptop webcam.
- **Tab 2: 🌲 Forest Reserve Simulation:** Renders an interactive 2D canvas reserve where users can drag-and-drop wildlife (`🐘`), poachers (`🦹`), cameras (`📷`), drones (`🚁`), paint trees (`🌲`), and observe the ORIGAMI equilibrium solve dynamically.

### 7.4. Launching the FastAPI Backend Service
```powershell
# Starts FastAPI server on http://localhost:8000
.\venv\Scripts\uvicorn.exe asg.serve.app:app --host 0.0.0.0 --port 8000
```
- Endpoints:
  - `GET /health` — System status, detector weights presence, device (CUDA/CPU).
  - `POST /detect` — Accepts image payload; returns calibrated bounding boxes and classes.
  - `POST /plan` — Accepts grid targets and budget; returns ORIGAMI marginals and comb actions.

---

## 8. Guidance for ChatGPT Codex: How to Proceed Safely

When modifying, extending, or answering questions on this repository:

1. **Do not modify files in `legacy/`:** If refactoring legacy logic, always write the refactored version into `src/asg/` and ensure `tests/unit/test_legacy_characterization.py` continues to pass.
2. **Always run `ruff` and `mypy` before committing:** Any new code must have explicit type annotations and pass `mypy --strict`.
3. **Adding New Baselines:** Implement new defender strategies by subclassing `asg.sim.baselines.base.BaselinePlanner` and registering them in `src/asg/sim/baselines/__init__.py`.
4. **Modifying the Simulator UI:** The interactive 2D reserve canvas is contained in `src/asg/serve/static/forest_simulator.html` and mirrored in the artifact directory. It uses plain HTML5 Canvas and JavaScript with zero external CDN dependencies, ensuring offline reliability.
5. **Reproducibility Guarantee:** Whenever running experiments, always log seed, git commit hash, environment versions, and save JSON metrics into `results/<experiment_name>/`.
