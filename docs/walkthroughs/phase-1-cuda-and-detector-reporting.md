# Phase 1 follow-up: CUDA preparation and detector reporting

Date: 2026-10-25. The human approved the CUDA setup plan and downloads above 1 GB.
This completes environment preparation, not the Phase 1 detector experiment.

## What changed

- Created `venv-gpu/` with PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130 from
  official PyTorch wheels. The original CPU environment remains available.
- Reused the tested common dependency versions through explicit package pins;
  `pip check` reports no broken requirements. Recorded observed Windows GPU
  constraints in `requirements/gpu-windows-py310-constraints.txt`. These constraints
  are not a portable hash lock.
- Added `scripts/check_cuda.py` for deterministic tensor/NMS checks and optional
  synthetic-frame inference from an existing local checkpoint. It records device
  information and booleans, without training or accuracy claims.
- The downloaded PyTorch wheel matched the SHA-256 published by the official
  index. Local ranged transfers preserved earlier progress during the slow download.
- Fixed AP extraction: Ultralytics `box.maps` is IoU-averaged AP and substitutes
  overall means for missing classes. The evaluator now uses `ap50`, `ap`, and
  `ap_class_index`, records class support and thresholds, and emits `null` for
  absent held-out classes. New detector records have schema version 2.0.
- `make train` previously ran evaluation rather than training. It now reports the
  missing training runner explicitly; `make detector-eval` names the actual task.
  Make's Python interpreter can be overridden for the GPU environment. GNU Make
  itself was unavailable, so those recipes were reviewed but not executed here.
- GPU environments are excluded from source audits, Git, Docker contexts, and
  Ruff discovery. No environment files or model binaries are intended as source.

## Verification and evidence

- `outputs/verification/cuda/cuda-check.json`: CUDA available on the RTX 5070
  Laptop GPU, compute capability 12.0. Tensor comparison, CUDA NMS, and YOLO
  inference on a zero image passed; predictor and output device were `cuda:0`.
- `outputs/verification/serving-integrity/cpu-final.xml`: 163 tests passed in
  the CPU environment, with no skips.
- `outputs/verification/cuda/gpu-env-cpu-suite.xml`: 163 tests passed in the
  CUDA environment, with no skips. These are the regular CPU-compatible tests,
  in addition to the separate hardware smoke check.
- `outputs/verification/cuda/pip-check.log`, `env.txt`, and `environment.json`:
  dependency validation and exact local versions.
- `outputs/gpu-setup/download-check.json`: official PyTorch checksum comparison.
- `docs/verification/phase-1-cuda.json`: final verification summary and source hashes.

The initial detector smoke check incorrectly inspected the original CPU wrapper.
The installed Ultralytics implementation makes a separate predictor copy. The
check was corrected to inspect the active predictor, and the API now reports that
device when available. The initial report is retained under
`outputs/verification/cuda-initial-wrapper-check/`; it is not an accuracy result.

## Open work and limitations

No detector training, held-out evaluation, calibration regeneration, or research
benchmark was launched. The time budget is pending under D6/D7. The human chose
to leave Git setup pending, so valid experiment revision provenance is unavailable.

A training runner was implemented in the subsequent
[training runner follow-up](phase-1-training-runner.md); reviewed experiment settings
and actual fits remain pending. The bundled subset has no independent held-out human, dog, or giraffe
sequences, which limits the perception claims it can support. The AP schema fix
does not repair historical per-class values; fresh evaluation is required.

Docker execution, a portable dependency lock, and clean-machine reproduction remain
unverified. No files in `legacy/` were modified. No phase completion tag was created.
