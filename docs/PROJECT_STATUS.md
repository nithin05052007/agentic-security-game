# Current status — 7 December 2026

The internship follow-up improves engineering and evaluation. It does not complete the original detector research roadmap.

## Verified in the recovered checkout

- CPU suite: 305 passed, 1 skipped (excluded historical results).
- Ruff lint/format checks pass; mypy passes across 84 source files.
- PyYAML typing stubs, missing in the previous GitHub CI run, are now a development dependency. A local pass is not a remote CI result.
- Fresh 400-episode planning benchmark: raw records, protocol, source/artifact hashes, environment, intervals and paired comparisons are included.

Use the [planning run](evidence/planning-20261207/README.md), [portfolio brief](portfolio/results_brief.md) and [walkthrough](walkthroughs/internship-evidence.md). The reactive baseline has the highest mean protected value in all four conditions. The full belief pipeline is not established as superior.

## Outstanding work

- Original deleted weights remain unavailable. The 2,483 thermal frames/labels have been reconstructed and a new bounded human-only pilot completed; [measured results](evidence/human-pilot-20261207/README.md) remain weak.
- Audit labels, small targets and independent class support before new detector training; freeze evaluation before inspecting a fresh sequence holdout.
- Replace historical calibration/sensor assumptions only after valid empirical evaluation, then rerun planning.
- Verify Linux container execution and isolate API belief state before multi-user serving.
- Dataset images and detector weights remain local; public evidence includes metrics, hashes and reproducible source.

The [historical status](PROJECT_STATUS_HISTORICAL.md) remains available for provenance. References there to running processes or deferred Git setup describe the old workspace, not current execution.
