# E6 Variant Wiring and CI Dependency Correction

## What changed

- Fixed `run_experiment_e6` to pass the configured `variant_a` flag into `B4OursPlanner`.
- Added a regression test that checks the planner settings for all four E6 variants.
- Corrected the results summary and paper text: the old `payoff_variant_a` entry actually ran Variant Main. E6 also predates the corrected sequence split and simulator semantics, so no E6 conclusion is currently supported.
- Updated CI to install the package with its declared development and serving extras.

## What was measured

No E6 experiment was run. The E6 experiment may exceed the repository's 30-minute approval threshold. The regression test exercises the runner with a fake environment and planner; it is not a scientific run and produces no empirical result.

## Verification

See the focused pytest and Ruff commands recorded in the task completion report. CI itself was not run because its dependency installation requires network access.

## Deviations and open questions

- Dependency versions are not locked yet. Producing a complete lock requires resolving the declared environment; this workspace has restricted network access, and a full PyTorch resolution/download can exceed 1 GB. Do not claim reproducible dependency installation until a lock is generated and checked in.
- Rerun E6 only after the experiment runtime is estimated below the approval threshold or explicit approval is given.

## Known risks

Historical generated PDF/report outputs and raw E6 artifacts still contain the old figures. They are left intact as provenance; regenerate them only from corrected logged runs.
