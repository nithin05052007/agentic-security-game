# Semester DSA delivery walkthrough

## Delivered scope

The human replaced the research-validation goal with a semester-three DSA
submission and a one-hour deadline. `docs/SEMESTER_SCOPE.md` records the plan.
The delivery is a self-contained local browser demonstration of a wildlife
patrol planner. Its Python backend uses adjacency lists, a BFS queue, a parent
dictionary, obstacle sets, a heap priority queue and greedy unit assignment.

The interface supports editable scores/obstacles, target budget, unit count,
computed routes, priority ranking, trace inspection and JSON export. The scenario
is explicitly synthetic. It makes no AI-accuracy, equilibrium, global-route
optimality or real-world UAV claim. Previous code, datasets, weights and results
remain preserved. No new model was trained for the course delivery.

## Verification

- `outputs/verification/native-training/semester-demo-tests.xml`: 11 dedicated
  checks pass, including a real localhost request and logged source verification.
- `outputs/verification/native-training/semester-full-suite.xml`: 267 tests pass,
  with no failures, errors or skips.
- `outputs/verification/native-training/semester-portable-tests.log`: six
  standard-library unittest checks pass with Python site packages disabled.
- `outputs/verification/native-training/semester-package-check.json`: a freshly
  extracted submission runs with `python -S`, passes the portable checks and
  reproduces the sample target list and routes.
- Ruff lint/format, mypy across the source and local Markdown links pass.
- `outputs/verification/native-training/semester-demo.png`: actual browser
  screenshot after Generate patrol plan succeeded. The live page shows computed
  graph counts, heap ranking and routes.
- Each live plan records input config, actual output, measured planning latency,
  Python environment and a genuine source snapshot under `results/semester-demo/`.

## Files to use

- `DSA_START_HERE.md`: minimal startup instructions.
- `START_DSA_DEMO.bat`: Windows launcher.
- `docs/DSA_PROJECT_REPORT.md`: report, pseudocode, complexity and limitations.
- `docs/DSA_DEMO_AND_VIVA.md`: presentation script and viva answers.
- `submission/Smart_Wildlife_Patrol_DSA_*.zip`: small standalone course package.
- `outputs/verification/native-training/semester-package.json`: exact current
  ZIP path, observed size, digest and sample-run path.

The package deliberately contains only an allowlist of course files, a real
sample, test evidence and source hashes. It excludes virtual environments,
datasets, model weights and the large research artifact tree. The student must
fill their own name/register number in the report.

## Deferred work

## Actual YOLO replay extension

The human requested actual live predictions and path planning together. The
optional `--live` server now reuses the selected trained checkpoint and local
thermal test frames, with no new training. Play/Pause/Next and a confidence
threshold control real per-frame inference. The same output shows YOLO boxes and
DSA paths; the interactive grid/ranking also update. This is sampled recorded
frame replay, not a live camera. Box-centre mapping and explicitly assumed
background scores are a classroom illustration, not GPS or calibrated threat.

Actual CUDA output is saved in
`outputs/verification/native-training/semester-live-smoke.json` and
`outputs/verification/native-training/semester-yolo-output.jpg`, with genuine
frame/checkpoint hashes and raw detections in the referenced run. The full suite
now passes 269 tests with no failures/errors/skips in
`outputs/verification/native-training/semester-live-full-suite.xml`. Targeted
live/DSA checks pass in `semester-live-tests.xml`. Standard-library manual mode
remains supported; optional replay requires the existing weights, data and
detector environment, which are excluded from the small submission archive.

## Deferred research work

Research calibration/postprocessing, additional detector comparisons, broad
simulation validation, publication work and production acceptance are deferred.
The previously running raw Phase 2 cache had already completed and is preserved;
it is not claimed to be fitted calibration. The recurring research automation
was deleted, so it cannot restart the old roadmap. Git remains deferred. No file
in `legacy/` was edited or deleted.
