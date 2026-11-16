# Advanced response audit and semester extension

## What changed

The core sensor-to-ranger loop was already working in the previous revision. This
iteration replaces the remaining greedy dispatch with exhaustive matching over the
bounded editor team. The objective first maximizes distinct reachable alerts served,
then minimizes total route cost, with deterministic ties. Rangers and drones match
separately so observation support and arrest capacity remain different roles.

`src/asg/semester/coordination.py` adds backtracking and observation-only heading
interception. Two consecutive adjacent sighting cells establish a heading. A bounded
projection checks for a BFS-reachable lead point, stopping at obstacles and grid
boundaries. No actor ground-truth position enters this function. Set prediction
horizon to zero for last-known-cell pursuit. Tracks expire after configurable
memory or when the last-known cell is searched empty. Predictions can be wrong on
turns; they are heuristics, not a learned movement model.

The operator view hides unsighted current actor positions while a simulation runs;
last-known sightings show question marks. The Show editor truth toggle reveals the
synthetic scene for explanation. Before running, editor objects remain visible.
The coordinated-team preset contains two drones, two rangers and three actors.

Mission statistics count actual detections, arrests, wildlife losses and traversed
patrol edges for this episode. Detection-to-capture time uses the first report and
actual capture tick, excluding actors without both timestamps. Mission report
exports the initial scene, source-logged plan and per-tick states/events/outcomes.
Reset clears the episode counters. Stale HTTP responses are rejected after edits.

## Evidence

- `outputs/verification/native-training/advanced-response-suite.xml`: 296 tests
  pass, including the existing solver, CPU, legacy and local HTTP checks.
- Regression tests verify a greedy-assignment counterexample, maximum distinct
  assignments, observation-only prediction, obstacles/row boundaries, actual
  episode count arithmetic, track expiry and settings bounds.
- Ruff source/tests/changed packager, all formatting, mypy (83 source files), and
  JavaScript syntax checks pass. Deferred research-script lint issues recorded
  by the preceding walkthrough remain untouched.
- `outputs/verification/native-training/advanced-response-smoke.json` contains
  genuine HTTP runs and source-logged plan paths. Default: 14 ticks, 2 caught,
  1 wildlife lost. Team: 17 ticks, 3 caught, 1 wildlife lost. These are single
  demonstration episodes, not evidence that the new pursuit policy is superior.

## Scope and limits

The exact unchanged SSE solver allocates static animal-target coverage under a
single rational follower. Observed-heading pursuit, multi-actor movement and
assignment are a separate heuristic execution layer. Sensors are synthetic and
perfect inside Manhattan radii, with no camera occlusion or false detections.
YOLO camera/file/thermal inference remains a separate actual-model demonstration;
a detected person is not a poacher. All actor movement cadence and grid positions
are synthetic. No training, downloads, research sweeps, Git initialization or
legacy edits occurred. Research phase acceptance remains deferred.
