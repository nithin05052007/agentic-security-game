# ASG Container Run Guide

This guide describes how to build and run the ASG containers locally. It is not a deployment readiness claim; clean-clone Docker execution has not been verified.

---

## 1. Prerequisites

- **Docker Desktop** (version 20.10+ with Docker Compose v2)
- **Local resources:** Hardware requirements and architecture compatibility have not been measured for the container.
- **Model Weights:** Not included in a clean checkout. Without weights, the API starts in degraded state and `/frame` returns HTTP 503.

---

## 2. Quick Start

### Option A: Docker Compose
Build and start both the FastAPI backend and Streamlit dashboard:
```bash
docker compose up --build
```

* **Surveillance REST API:** `http://localhost:8000` (Swagger docs at `/docs`)
* **Operator Dashboard:** `http://localhost:8501`

To enable detector inference, set `ASG_HOST_MODEL_WEIGHTS` to a local weights
file and start with the example override:

```bash
docker compose -f docker-compose.yml -f docker-compose.model.example.yml up --build
```

The override mounts the file read-only into both containers and points
`ASG_MODEL_WEIGHTS` at it. The default Compose file does not package or mount
model weights.

The Docker image sets `ASG_REPO_ROOT=/app` so its installed package resolves the
copied configuration and calibration artifacts correctly. Editable installs
discover the source checkout automatically. For a non-editable local install,
set `ASG_REPO_ROOT` to the absolute directory containing your runtime assets.

Thermal replay resolves `data/splits/manifest_v1.json` against the local
`dataset/{train,valid,test}/images` folders. Mount both the manifest directory and
the dataset to use replay in a container. Stale absolute paths in exported
`test.txt` files are not used by the dashboard. Webcam inference requires the
separate local optical detector `yolo26n.pt`; continuous capture uses the camera
on the server host and starts only when explicitly enabled.

To stop the containers:
```bash
docker compose down
```

### Option B: Local Python Environment
```bash
# 1. Start FastAPI backend (Terminal 1)
python -m uvicorn asg.serve.api:app --host 0.0.0.0 --port 8000

# 2. Start Streamlit Dashboard (Terminal 2)
streamlit run src/asg/serve/dashboard.py --server.port 8501
```

---

## 3. Automated Verification & Smoke Testing

Run the endpoint smoke suite with its deterministic detector stub:
```bash
pytest -s tests/smoke/test_endpoints.py -q
```
Expected output:
```text
Running ASG Surveillance Microservice Smoke Tests...
  [PASS] /health: status=healthy, version=0.7.0 (when detector weights load)
  [PASS] /reset: belief filter initialized
  [PASS] /frame: zero detections returned by the test stub
  [PASS] /belief: grid=10x10, max_threat_cell=0
  [PASS] /plan: patrol waypoints returned
ALL SMOKE TESTS PASSED!
```

---

## 4. API Endpoints Reference

| Method | Endpoint | Description | Sample Input / Output |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Health check & model status | `healthy` when detector weights load; `degraded` when unavailable |
| `POST` | `/reset` | Reinitializes spatial belief filters | Returns `{"status": "reset_successful"}` |
| `POST` | `/frame` | Detection & probability calibration | Payload: `{"image_base64": "..."}`; Returns calibrated boxes |
| `GET` | `/belief` | Returns 2D threat & animal fields | Returns `{"threat_belief": [...], "animal_valuation": [...]}` |
| `POST` | `/plan` | Plans with ORIGAMI, SUQR, or uniform coverage | Payload: `{"budget": 2.0, "solver": "origami", "seed": 42}`; Returns `{sampled_patrol_cells: [...]}` |

`solver="suqr"` runs the existing SUQR optimizer with its configured function
defaults, including 20 restarts. `origami` and `uniform` report defender utility
against a rational best response; `suqr` reports the expected utility under its
bounded-rational response. The seed controls SUQR initialization and patrol
sampling, so identical state and request values repeat the discrete patrol.

---

## 5. Troubleshooting & Limitations

* **Port Conflict:** If port 8000 or 8501 is occupied, adjust `ports` in `docker-compose.yml`.
* **CPU Limitations:** Container inference and solver performance require measurement on the target hardware.
* **Operational Scope:** Planning uses an abstract synthetic coverage environment. Historical sensor artifacts require reevaluation on the corrected sequence split.
* **Windows sandbox:** Async API and Streamlit AppTest checks require local loopback initialization. In this environment, the sandbox blocks Python's `socketpair()` fallback; these checks pass when run outside that sandbox. They are no longer skipped for Windows generally.
