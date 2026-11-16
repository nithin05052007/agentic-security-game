# Phase 1 continuation: native fitting, provenance and E1 reporting

This is an engineering/execution continuation, not Phase 1 completion. The human
authorized necessary training/run time and explicitly left Git deferred on
2026-10-25. No repository was initialized or revision invented.

## What changed

- The offline artificial-image SDK check now exercises actual CUDA fitting,
  trainable-weight changes, checkpoint saving, validation export, and COCO area
  matching. It has a hard parent timeout and separate cooperative fit deadline.
- Fixed the SDK's reserved `name=model` behavior by using `fit/`. Native fitting
  had exposed the mismatch that stub trainers missed.
- Training/evaluation support explicit source-snapshot provenance: archive source
  bytes, hash its manifest, record unavailable Git honestly, and reject mutations
  during the run. Evaluation verifies archived training code independently of
  updated evaluation code. Default Git mode still requires clean provenance.
- Replaced hardcoded historical E1 comparison and causal leakage-delta claims with
  a dry-run-first completed-fit evaluator. It verifies data, checkpoint and source
  records, saves raw curves/confusion/COCO inputs, and logs failures.
- E1 reports use validated timestamp records. Removed fixed fallback detector
  scores, fixed dataset percentages and invented leakage bars. Figure/table
  defaults now stay in Phase 1. Later-phase historical generators require an
  explicit option. Routine formatting/import cleanup also touched helper scripts;
  no later-phase algorithms were implemented in this continuation.
- Replaced incorrect real/synthetic inference with official directory metadata.
  All bundled sequences are real, including IDs above 300. Unknowns stay unknown.
- Preserved v1 and introduced v2 with independent elephant/lion support in every
  split, retaining whole-video boundaries. Human/dog/giraffe remain unsupported in
  held-out data. Final models must not restart from the v1 pilot.

## Measured artifacts

- Latest completed artificial SDK training/COCO check:
  `outputs/verification/native-training/20261025T091011821698Z/smoke.json`, with
  worker log, checkpoint and synthetic-evaluation JSON beside it. These are
  artificial fixtures, not BIRDSAI accuracy measurements. Earlier failed checks
  are retained, including fixture-extension and SDK-name mismatches.
- BIRDSAI v1 integration pilot:
  `results/E1_pilot/20261025T085805067708Z/metrics.json`, with config, source archive,
  seed/hash, environment and checkpoint. It completed one epoch and recorded low
  validation scores. Its test independence does not extend to v2.
- Verified source listing responses:
  `outputs/verification/native-training/official-source-listings/`; derived hashes
  and membership in `data/metadata/birdsai_sequence_sources.json`.
- V2 data audit: `results/E1_data/20261025T091429062515Z/metrics.json`, with source,
  input hashes and environment. See [data provenance](../DATA_PROVENANCE.md).
- Final verification records and capacity/matrix execution status are being saved
  under `outputs/verification/native-training/` and `results/`. Do not interpret
  an in-progress run or a planned matrix as a measured result.
- Both final environment suites pass 248 tests, with no failures or skips, in
  `outputs/verification/native-training/cpu-suite.xml` and
  `outputs/verification/native-training/cuda-environment-suite.xml`.
  Offline packaging compares every packaged Python file with current source;
  summary: `docs/verification/native-training-and-e1.json`.
- Original-format curation/extraction has tiny artificial end-to-end tests,
  including independent human support and profile recovery. Real original
  annotation parsing passes preflight on all downloaded annotation CSV metadata;
  the first completed real-image archive matches that metadata. The second
  archive and full data preparation remain in progress at this checkpoint.
- The approved coordinator is active under
  `outputs/phase1-pipeline/20261025T103056892467Z/state.json`. The human explicitly
  approved 30-minute continuation checks; automation
  `continue-security-game-project` is active. An initial schedule request had been
  rejected by automatic approval review for missing explicit consent; that consent
  was then supplied and creation succeeded.

## Deviations and open risks

The original Git-SHA protocol is replaced only under explicit human authorization
by archived source bytes plus a content hash. Git remains absent. This does not
audit initial pretraining data overlap, infer dataset licensing, or repair old logs.

Three training seeds and resolution/model comparisons are planned in
[the execution plan](../PHASE1_EXECUTION_PLAN.md). Current pilots are not that
comparison. Source/area metrics use the standard COCO evaluator, whose AP
integration differs from SDK AP; both are labeled separately. No synthetic source
or independent rare-class accuracy can be estimated from missing examples.

Per-fit deadlines are cooperative. The artificial SDK check has a hard parent
timeout; long research execution needs explicit per-worker timeouts and retained
failure records. No file in `legacy/` was modified. Docker/remote CI, complete
dataset coverage and later-phase acceptance remain outstanding.
