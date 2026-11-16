# Interactive wildlife studio walkthrough

## Human-requested delivery

The semester DSA scope was extended at the human's request with a forest editor,
game-theory comparison, drones, ground rangers, CCTV, a more polished map and
multiple real detector inputs. No research training/download was resumed.

The main localhost page now has Forest Sandbox, Vision Studio and Algorithm Lab.
The earlier interface remains at `/classic`. Studio implementation lives in
`src/asg/semester/{forest.py,vision.py,studio.html,studio.css,studio.js}`.
The original solver algorithms were reused, not changed.

## Behavior

- Paint animal species/values, synthetic poachers, drones/rangers, CCTV, trees
  and water. Inspect, erase, save/load scenes and preserve edits in local storage.
- Exact SSE, greedy and uniform strategies are evaluated on the same configured
  static security game. A comb sample selects patrol destinations; BFS connects
  them to unit starts. Expected utilities and toy movement outcomes are distinct.
- Run/Step/Reset moves the synthetic actors. Drones, rangers and CCTV have explicit
  Manhattan sensor footprints; observations appear in the event log. Sensor-only
  knowledge changes the planner's input threats. There is no occlusion/flight model.
- Actual vision sources include thermal replay, laptop webcam (local OpenCV or
  browser capture), local video and image. Existing COCO weights serve normal RGB
  camera images; the thermal checkpoint remains separate. No automatic download.
- The camera starts only on user action, and Stop releases it. Images are processed
  locally in memory, not saved. Real people remain labelled person, not poacher.
- Foreign Origin POST requests are rejected. Models and local assets are allowlisted.

## Verification and evidence

- `outputs/verification/native-training/studio-full-suite.xml`: **281 tests**, no
  failures/errors/skips, including existing game correctness tests.
- Ruff lint/format, mypy across the source, and Node's JavaScript syntax check pass.
- `studio-smoke.json`: actual laptop camera open, CUDA inference and camera release.
  No personal camera image was saved. The browser's webcam controls were also
  exercised: an actual person detection appeared, then Stop released capture.
- `studio-final-smoke.json`: final static plan, drone/ranger types, CCTV count,
  observed simulated actor, local-image inference and foreign-Origin rejection.
- `studio-forest.png`: actual browser forest screenshot after a plan and one step,
  showing drone, camera, water, target rings, routes and strategy values.
- The earlier `semester-live-smoke.json` records actual thermal predictions and
  path overlay. These interactive checks are not detector accuracy benchmarks.

The test fixture labels and synthetic scene values are not real wildlife statistics.
Every recorded course plan saves source/config/seed/environment and a source
snapshot under `results/semester-demo/`. Git stays explicitly deferred.

## Limitations and handoff

Static game probabilities do not establish time-dependent route feasibility.
Toy moving actors pursue nearest targets, not the static game's single rational
best response. All units move one grid edge per step. Sensor ranges are classroom
assumptions. Detector labels are imperfect. No GPS, collision avoidance, field
safety, tracking or calibrated person-threat claim is made.

Use `START_YOLO_DEMO.bat`, then http://127.0.0.1:8765. Controls and dependency
distinctions are in `docs/STUDIO_GUIDE.md`. Manual DSA mode remains portable;
SSE needs NumPy/SciPy and optional real vision needs the existing model/environment.
The small submission archive excludes weights, datasets and virtual environments.
