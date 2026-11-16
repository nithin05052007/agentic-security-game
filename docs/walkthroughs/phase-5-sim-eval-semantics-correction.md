# Phase 5 Follow-up: Simulator and Evaluation Semantics Correction

**Status:** Implemented; targeted regression tests pass; API integration tests remain blocked by Windows asyncio TestClient startup  
**Scope:** Preserve committed marginal coverage separately from sampled patrol actions; clarify the primary simulator's abstraction.

## What changed

- `GreenSecurityEnv.step()` now treats its Gymnasium action as a mixed marginal-coverage vector, projects it to the configured resource budget, samples a patrol action, and advances the environment.
- Added `GreenSecurityEnv.step_with_patrol(coverage, realised_patrol)` for planners that sample actions themselves. The attacker receives the committed marginal coverage; interception and patrol-waste accounting use the realized binary assignment.
- The realized route-feasible patrol is allowed outside the marginal support because a physical path controller can occupy transit cells that have zero game-theoretic marginal coverage; attacker choice still uses the marginal strategy.
- Updated package experiment runners, benchmark scripts, diagnostic loops, and planner-driven tests to pass both planner outputs.
- Added regression coverage that captures the values delivered to the attacker transition and verifies that marginals and realized assignments remain distinct.
- Regression follow-up: the B6 route-feasible planner's physical next cell can be outside its game-theoretic marginal support. The environment now accepts that route action while preserving marginal coverage for attacker choice; the B6 closed-loop regression passes.
- Clarified that the core environment is an abstract cell-coverage model. Its scripted UAV orbit controls sensor footprints and is not coupled to sampled patrol cells. The path-planning extension is not integrated into the primary evaluator.
- Marked existing simulator-derived summaries and paper claims as historical pending reruns with the corrected evaluation semantics. No new experiment results were generated.

## Measurements and logs

No measurements were produced in this correction. Existing result files remain unchanged and must not be presented as results from the corrected evaluator.

## Deviations from the specification

- The primary simulator still does not model physical route execution, battery, terrain, or interception radius. Those remain limitations; this correction prevents documentation from implying that the primary evaluator includes them.
- The repository has no `.git` metadata, so a phase branch could not be created and no source revision can be recorded here.
- Targeted simulator, B6 path-planning, calibration, and split-leakage tests pass. The 113-test suite excluding the two TestClient modules passes. Those two modules stall in Windows asyncio socket-pair initialization before application startup.

## Open questions and risks

- Rerun affected simulator experiments before making protection-outcome claims.
- Decide separately whether physical path feasibility should become part of the primary evaluator or remain an explicitly separate extension.
- Prior experiment JSON files do not contain enough run provenance to reconstruct every historical invocation from the artifact alone.
