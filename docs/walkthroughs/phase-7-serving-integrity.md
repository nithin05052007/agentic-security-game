# Phase 7 follow-up: serving integrity and verification

Date: 2026-10-25. This is corrective work on the existing serving phase. It does
not mark all phase acceptance criteria complete or validate historical experiments.

## What changed

- SUQR API requests now invoke the SUQR optimizer. Uniform coverage is bounded by
  one and reports utility against a rational best response rather than a zero
  placeholder. Requests accept a seed for restarts and patrol sampling.
- API detection counts count objects, independently of how many grid cells a box
  overlaps. Unknown classes remain neutral. Startup does not reuse a stale
  detector when weights disappear; shutdown clears model and filter references.
- Perception rendering returns from its own function when artifacts are missing,
  leaving the forest tab available. Calibration is loaded only for thermal replay.
  Replay uses the same manifest resolver as calibration, handles empty and
  single-frame sequences, and matches sequence IDs exactly. A session reuses its
  detector until the file path or modification time changes.
- Removed invented wildlife hot spots, a fixed baseline comparison, and an unused
  solver selector. Snapshots explicitly start from filter priors. Webcam scores
  are raw optical scores, and webcam inference requires its own local optical
  weights. Continuous server-camera access is opt-in and releases capture on exit.
- The browser animation is labeled as an independent illustration. Its stochastic
  motion and coverage rule are not the Python benchmark or a validated flight model.
  Single Python episodes display computed metrics without a baseline comparison;
  no-attack-value episodes display an undefined protection percentage.
- RTSP/HTTP sources preserve their URL syntax. Video capture is released when a
  generator is closed, a source cannot open, or reading raises an exception.
- `ASG_REPO_ROOT` resolves assets for non-editable installs, with `/app` set in the
  Docker runtime. A wheel includes the HTML asset. The dashboard requires
  Streamlit 1.65 for its native iframe API.

## What was verified

- The working interpreter is `venv/Scripts/python.exe`. Earlier missing-dependency
  statements came from checking another interpreter.
- A local loopback probe fails to complete inside the sandbox and succeeds outside
  it. Blanket Windows skips were removed; API and headless Streamlit tests ran
  outside the sandbox. The full CPU suite passed: **159 tests, no skips**.
  Machine-readable results: `outputs/verification/serving-integrity/cpu-suite.xml`.
- The earlier focused run passed 45 tests, including a small real SUQR solve and
  headless dashboard interactions. Its artifact is
  `outputs/verification/serving-integrity/focused.xml`; the later full suite also
  includes subsequent regressions for neutral classes, lifecycle, and streaming.
- An offline setuptools wheel build succeeded. Importing from the built wheel
  resolved the runtime root, loaded the existing calibration artifact, and found
  the packaged HTML. Artifact: `outputs/verification/serving-integrity/wheel-check.json`.
  This used existing local dependencies and is not a clean-machine installation.
- Ruff, mypy, Markdown links, and the legacy/credential audit are recorded in the
  accompanying verification summary after final checks.

Verification outputs are local, ignored artifacts. No scientific benchmark or
training result was generated. Test stubs do not establish real detector accuracy.

## Decisions and remaining work

The human confirmed D1–D4 in SPEC §11. D6 selects CUDA training; a local probe found
an RTX 5070 Laptop GPU with 8,151 MiB memory and driver 610.88. The time budget is
still pending. The original `venv/` remains CPU-only. The subsequently approved
[CUDA setup](../GPU_SETUP_PLAN.md) is verified in `venv-gpu/`; the final source
passes 163 tests in each environment, without skips. No training run was launched.

Docker is not available on this machine's command path, so the image and Compose
runtime remain unverified. Current calibration lacks split-manifest provenance
and must be regenerated after detector retraining on the corrected split.
ONNX numerical checks do not establish labeled-test mAP parity. Synthetic-frame
GPU inference was checked in the follow-up; current held-out detector accuracy,
sustained streaming, and GPU/edge latency were not measured.

The service keeps one process-wide scenario state. Multi-client scenario isolation
and concurrent state updates require further design before operational use.
The dependency ranges are not a portable lock file. No Git metadata is present,
so there is no commit SHA, phase branch, or completion tag for this work.

No files in `legacy/` were changed. Existing defaults used by the demo are not
substitutes for the confirmed research evaluation configuration.
