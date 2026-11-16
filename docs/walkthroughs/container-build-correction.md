# Container Packaging and Model Mount Correction

## What changed

- The Docker build now copies `README.md` and `src/` before installing the project, so setuptools has the files required for package metadata and source discovery.
- The image no longer copies weight files that are ignored by Git. `ASG_MODEL_WEIGHTS` selects an optional model file, and both API and dashboard resolve the same configured path.
- Added `docker-compose.model.example.yml` to mount user-supplied weights read-only into both services.
- Docker health checks now require `/health` to report `healthy`; a service without weights remains degraded and is not marked healthy.
- The deployment guide now describes missing weights and local-only scope. The historical latency report no longer calls reciprocal single-frame latency continuous throughput.
- Dashboard replay and webcam inference now show an unavailable-artifact message without returning from the app, so the independent forest simulation tab still renders.

## Verification

- Both Compose YAML files parsed successfully.
- Follow-up discovery found Streamlit and the quality tools in `venv/`; the earlier missing-dependency conclusion came from selecting the wrong interpreter. Headless dashboard and API integration checks subsequently passed using that environment outside the sandbox.
- Model path unit tests and the degraded-health regression test passed.
- Ruff, mypy, local Markdown link check, and CPU checks passed. Blanket Windows skips were removed after a loopback probe isolated the socketpair issue to the sandbox.
- The Docker runtime now sets `ASG_REPO_ROOT=/app`; an offline wheel build and built-wheel asset/import check passed. See [the serving integrity follow-up](phase-7-serving-integrity.md) for verification artifacts and remaining limitations.

## What was not measured

No Docker image was built or run. Building installs the PyTorch/runtime stack, and the repository requires approval before downloads that may exceed 1 GB. Clean-clone container execution therefore remains unverified.

## Known limitations

The container does not bundle the BIRDSAI dataset or model weights. The dashboard's replay mode needs dataset files mounted separately; the synthetic simulator view can operate without them.
