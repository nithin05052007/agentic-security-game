# Sensor-to-ranger response correction

The human identified that the polished editor did not show the intended anti-poaching
response. Inspection confirmed that sensors logged sightings but did not redirect units,
and drones could trigger capture. The original Antigravity-style browser animation in
`src/asg/serve/static/forest_simulator.html` has a browser-only coverage heuristic;
its own comments distinguish that rule from the Python solver. It was read, preserved,
and used as behavioural reference for visible detection/dispatch.

## Changes

- Explicit CCTV/drone/ranger source reports, retained last-known cells, no hidden
  actor positions in response dispatch. Empty searched reports clear.
- Ground rangers dispatch to distinct alerts by BFS distance. Drones track and
  report, never arrest. Ground-only game resource budget; no-ranger warning.
- Reconstructed response routes and live command panel; searches continue after
  initial patrol destinations and after wildlife loss.
- Synthetic attacker evaluates static coverage/reward/capture penalties instead
  of blindly selecting the closest animal. Cadence is editable (1–5 ticks).
- Default sensor-only scene; current editor scenes are preserved. `/?demo=response`
  opens the current default without loading the old saved scene.

## Stackelberg scope

`forest.plan_forest` calls the unchanged exact `asg.game.sse_lp.solve_sse_lp`;
this includes attacker payoffs and follower best-response constraints, unlike the
original prototype's legacy maximin LP. It computes randomized static animal-target
coverage and compares uniform/greedy on the same payoff game. BFS pursuit is a
heuristic extension, not a dynamic Stackelberg equilibrium. This semester project
has no field validation or AI poacher classification. The model demo and synthetic
sensor detection remain explicitly separate.

## Verification

Regression tests in `tests/unit/test_semester_studio.py` cover CCTV route override,
ground-only arrest, hidden-position independence, stale-detection input rejection,
coverage-aware actor targeting, movement validation and repeatable default arrests.
See `outputs/verification/native-training/response-full-suite.xml` and
`response-smoke.json` for actual saved checks and outcomes. Source snapshots are
recorded with the HTTP planned run. No research training or downloads resumed,
Git stayed deferred, and legacy files were preserved.

Actual verification: **288 tests passed** in `response-full-suite.xml`; Ruff and
mypy passed. HTTP smoke `response-smoke.json` recorded two arrests after 14 ticks
and one wildlife loss for seed 17. This is one illustrative run, not a success-rate
benchmark. The planner snapshot is `results/semester-demo/20261025T180436997737Z`.

Broad lint also exposed 12 existing warnings/errors in deferred research scripts
(`make_report_tables.py`, `run_regime_sweep.py`, `test_pool_throughput.py`).
Those scripts were left unchanged. Lint on source, tests and the changed course
packager passes; formatting passes across source/scripts/tests.
