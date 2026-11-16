# Phase 7 Walkthrough: Industrial Engineering, Serving, and Deployment

**Date:** 2026-10-20  
**Phase Status:** Historical implementation record; deployment verification pending  
**Package:** `asg.serve`, `asg.perception`  

---

## 1. Executive Summary

This walkthrough records historical implementation work from Phase 7. Current
serving fixes and Windows integration verification are recorded in the
[serving integrity follow-up](phase-7-serving-integrity.md). Clean-clone Docker
execution, sustained streaming, and edge-device performance remain unverified.
1. **FastAPI Service (`src/asg/serve/api.py`):** REST endpoints with Pydantic schemas for thermal frame perception, 2D Bayesian spatial belief tracking, and ORIGAMI Stackelberg patrol planning.
2. **Interactive Streamlit Dashboard (`src/asg/serve/dashboard.py`):** Web control center displaying real-time video feed, bounding boxes, 2D spatial threat heatmaps, wildlife valuation overlays, and drone waypoint allocations.
3. **ONNX Export & Parity Verification (`src/asg/perception/export_onnx.py`):** Converted fine-tuned YOLO26n detector into standard ONNX format (`best.onnx`, 9.3 MB) with verified numerical parity ($\max |\text{PyTorch} - \text{ONNX}| = 0.000336 < 10^{-3}$).
4. **Containerization & Deployment (`Dockerfile`, `docker-compose.yml`):** Multi-stage production Docker container with non-root security execution and health checks.
5. **Model Card, Limitations & Metadata:** Published official `docs/model_card.md`, `docs/limitations.md`, `CITATION.cff`, and updated `README.md`.

This historical walkthrough recorded earlier checks. The follow-up includes
local linting, typing, the CPU suite, Windows API integration, headless Streamlit
checks, and a built-wheel import check. No remote CI or clean-clone container
build was run in this session.

---

## 2. Deliverables & Implementation Details

### 2.1 Pydantic Request/Response Schemas (`src/asg/serve/schemas.py`)
- `HealthResponse`: Service health state, semantic version (`0.7.0`), model status, and device.
- `DetectionItem`: Bounding box `[xmin, ymin, xmax, ymax]`, integer class ID, class name, raw confidence score, and calibrated probability.
- `FrameDetectionRequest` / `FrameDetectionResponse`: Base64 image payload handling with execution latency tracking.
- `BeliefStateResponse`: Flattened $H \times W$ threat belief and animal valuation arrays.
- `PatrolPlanRequest` / `PatrolPlanResponse`: Patrol budget $m$, solver selection (`origami`, `suqr`, `uniform`), continuous coverage $x$, and discrete waypoint assignments $A$.

### 2.2 FastAPI Microservice (`src/asg/serve/api.py`)
- **Endpoints:**
  - `GET  /health`: Health status and model readiness.
  - `POST /frame`: Runs thermal perception, calibrates detection confidences, maps bboxes to grid cells, and steps the 2D Bayesian spatial belief filter.
  - `GET  /belief`: Returns current spatial threat probabilities and animal concentration fields.
  - `POST /plan`: Constructs security game payoffs, solves for optimal Stackelberg coverage via ORIGAMI, and samples discrete patrol waypoints via comb sampling.
  - `POST /reset`: Resets belief filters to baseline prior.
- **Integration Tests:** `tests/unit/test_api.py` (5/5 passed).

### 2.3 Interactive Streamlit Dashboard (`src/asg/serve/dashboard.py`)
- Real-time video/sequence stream playback with adjustable confidence thresholds and patrol budgets.
- Side-by-side visualization of:
  - Aerial thermal camera feed with colored bounding boxes (threats = red, wildlife = green).
  - 2D Spatial Threat Belief Heatmap ($10 \times 10$ grid).
  - 2D Patrol Coverage Heatmap with sampled drone waypoint overlays.
- Key telemetry KPIs: active threats, wildlife targets, and defender expected utility.

### 2.4 ONNX Model Export & Numerical Parity (`src/asg/perception/export_onnx.py`)
- Exported YOLO26n PyTorch model to `runs/detect/yolo26_birdsai/weights/best.onnx` (9.3 MB, opset 18, onnxslim optimized).
- **Parity Test Results:**
  - Maximum Absolute Difference: $0.000336$ ($< 10^{-3}$)
  - Mean Absolute Difference: $0.000002$ ($2 \times 10^{-6}$)
  - Parity Status: **PASSED** (recorded in `onnx_verification.json`).

### 2.5 Container Packaging (`Dockerfile`, `docker-compose.yml`)
- Multi-stage Docker build separating build-time dependencies from the runtime image; clean-clone build remains unverified.
- Hardened non-root user execution (`asguser`, UID 1000).
- Automatic health check probing `/health`.
- Compose orchestration defining microservice (`port 8000`) and dashboard (`port 8501`).

### 2.6 Documentation Package
- `docs/model_card.md`: Standard Hugging Face / Google model documentation.
- `docs/limitations.md`: Complete analysis of thermal noise target drop-out, lack of geo-referencing, solver scaling, and honest negative results.
- `CITATION.cff`: Academic citation metadata.
- `README.md`: Complete system overview with ASCII architecture diagram and quickstart guide.

---

## 3. Quality Gate & Standards Compliance

- **Ruff Linter:** 0 errors (`ruff check src/ tests/`)
- **Ruff Formatter:** All 61 files compliant with 88-char standard (`ruff format --check src/ tests/`)
- **Mypy Type Checking:** Strict mode clean on all 52 source files (`mypy --strict src/asg`)
- **Pytest:** 45/45 passed in 20.8 s
- **Data Leakage Check:** 0 sequence, frame, or hash overlap across splits
- **Legacy Integrity:** Byte-identical SHA-256 verification on all 12 files in `legacy/`.
