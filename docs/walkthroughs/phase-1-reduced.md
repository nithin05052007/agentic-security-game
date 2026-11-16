# Phase 1 reduced-scope execution

## Decision and completed training

On 2026-10-25 the human explicitly chose to finish sooner with the three completed
YOLO26n/640 runs, seeds 17, 29 and 43. This supersedes the original 18-fit protocol.
The original coordinator and matrix were stopped after verifying their Windows
process identities. No data, checkpoint or legacy file was deleted.

Original ledger: `outputs/phase1-matrix/20261025T111652987235Z/state.json`.
Its `state-before-scope-reduction-*.json` preserves the original state. Four fits
had completed, including one 960px fit. The fifth fit was interrupted and its
metrics explicitly marked cancelled; it cannot be evaluated as a completed fit.
The extra resolution artifacts are retained but excluded from the primary report.

The primary training records are:

- `results/E1_training/yolo26n_640/seed_17/20261025T111712721163Z/metrics.json`
- `results/E1_training/yolo26n_640/seed_29/20261025T120033928740Z/metrics.json`
- `results/E1_training/yolo26n_640/seed_43/20261025T131514057569Z/metrics.json`

## Evaluation and provenance

`scripts/finish_phase1_reduced.py` verifies all three saved training records,
checkpoint SHA-256 values, and archived training source. It fixes the model cell
by the human scope decision, then selects a representative seed by median
validation AP50:95 before any test evaluation. It does not compare against the
excluded 960px run or select by held-out performance.

Selection: `results/E1_selection/reduced-20261025T155641902683Z/metrics.json`.
Evaluation ledger: `outputs/phase1-reduced/20261025T155641902683Z/state.json`.
Every completed evaluation has config, seed, environment, copied checkpoint,
dataset fingerprints, archived source, COCO inputs, curves and confusion counts.
An initial path-guard failure occurred before evaluation; its log and failure
history remain. The guard now allows reduced-ledger evaluation only, with tests
rejecting training there and rejecting sibling-directory escapes.

Git remains deferred by the human. Source snapshots are genuine content hashes,
not Git revisions. Initial checkpoint pretraining overlap is not audited.

## Deviations and risks

Original Phase 1 task 3 is not fulfilled in full. YOLO26s/YOLO11n comparisons and
the complete resolution comparison are omitted. This is a reduced-scope completion
decision, not evidence that YOLO26n/640 is the best model or resolution.

The custom curated dataset has 2,483 real images, split 1,683/400/400 by original
video group. It is neither the official benchmark partition nor the complete
archive. Data evidence is in
`results/E1_official_data/20261025T111254022290Z/metrics.json`.
Clean known-class curation changes prevalence. Dog has no held-out support;
lion has no test support. Synthetic-source and absent-class AP stay unsupported.
Only three training seeds are available; seed intervals do not quantify
uncertainty across unseen reserves or independent video populations.

Fresh calibration, empirical noise tables, belief parameters, simulation results
and later-phase acceptance remain outstanding. Old calibration artifacts must
not be presented as validated for the newly selected detector.

## Measured outcome and acceptance

The three held-out evaluations completed. The generated aggregate is
`results/E1_summary/20261025T160451299683Z/metrics.json`, with the Markdown table,
300 DPI PNG and vector PDF alongside. Overall SDK AP50:95 mean is 0.03023 and
human AP50:95 mean is 0.01740. These are poor results and do not support a useful
human detector or downstream protection improvement. See `docs/PHASE1_RESULTS.md`.

- Whole-sequence leakage passes on the primary 1,683/400/400 split.
- Three completed fits and evaluations have verified archived training provenance.
- Selected checkpoint is configured from the validation-only representative seed.
- The `make figures` recipe commands generated current E1 tables and figures;
  `make` itself is absent from the Windows command path. The aggregate plot was
  visually inspected and has labelled fraction axes, seed-only intervals and
  colorblind-safe colors.
- Ruff lint/format and mypy pass. CPU and CUDA-environment suites each pass
  254 tests with zero failures, errors or skips. Logs:
  `outputs/verification/native-training/reduced-cpu-suite.xml` and
  `outputs/verification/native-training/reduced-cuda-suite.xml`.
- Primary data CLI defaults now follow `configs/data.yaml`; regression tests
  prevent silently checking/exporting an obsolete manifest.
- Local Markdown links pass; CHANGELOG, README, status and results docs updated.

Original task 3 comparisons are explicitly waived under the human amendment;
day/night stratification remains unmeasured because its metadata is unvalidated.
The accepted scope is the reduced data/detector report, with these limitations.
