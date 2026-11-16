# Phase 1 follow-up: explicit training runner

Date: 2026-10-25. Scope: training preparation and software contracts. No real model
fit, held-out evaluation, or research benchmark was launched.

## Implementation

- Added `asg.perception.training` and mandatory Hydra settings in
  `configs/training.yaml`. `make train` now invokes the runner; its default is a
  dry run. Research hyperparameters and the time budget have no invented defaults.
- Plans validate the sequence manifest and configured paths, reject duplicate or
  ambiguous image names, require explicit label files, and fingerprint all inputs.
- Execution requires a clean committed Git revision and appropriate long-run
  approval. Git remains untouched, matching the human's pending-setup decision.
- Each fit gets isolated input copies, split lists, dataset YAML, checkpoint,
  seed/config hash, versions, and status artifacts. The source dataset is not used
  as the SDK's writable training copy. Validation is fixed to val and class
  collapsing/filtering cannot override the declared BIRDSAI roles.
- Cooperative callbacks request a stop at the time budget without enabling the
  SDK timed mode that can rewrite epochs. Partial/time-limited fits are labeled;
  the runner records a last epoch index rather than claiming complete epochs.
- A missing checkpoint, input/snapshot mutation, source revision change, or altered
  batch/epoch/resolution configuration prevents a completed result.
- Replaced leakage-check assertions with explicit raises, preserving the API while
  ensuring Python `-O` does not remove required validation.

## Verification

- Full CPU suite: **195 passed, no skips**, in each of the existing CPU and CUDA
  environments. XML artifacts:
  `outputs/verification/training-runner/cpu-suite.xml` and
  `outputs/verification/training-runner/cuda-environment-suite.xml`.
- Focused runner, input resolver, and leakage checks used stub trainers and
  synthetic files. Artifacts: `outputs/verification/training-runner/focused.xml`.
  Stub checkpoints and stub metrics are not empirical detector results.
- Read-only dataset preflight resolved the current manifest and found all listed
  label files. It confirmed the existing sequence-separation checks and the missing
  committed revision. Artifact:
  `outputs/verification/training-runner/dataset-preflight.json`.
- The Hydra configuration preview works. The unconfigured CLI refuses execution
  at the first mandatory value, before model loading. Logs are under
  `outputs/verification/training-runner/`.
- Ruff, mypy, local Markdown links, and legacy/credential audit are recorded in
  `docs/verification/training-runner.json` after final checks.

## Deviations, open questions, and risks

Phase 1 is not complete: the compute budget and reviewed training configurations
are pending, Git setup was explicitly left pending, and no model comparison was
run. The runner does not infer the training history or licensing of an input
checkpoint from its hash. Actual SDK fitting behavior still needs a reviewed pilot.

The timer is cooperative, so setup, validation, or a long operation can overrun.
The regular suite uses stubs for fits and does not establish detector accuracy,
CUDA training throughput, or end-to-end training reproducibility. Required rare-class
held-out data is still absent. GNU Make itself was unavailable for recipe execution.

No files in `legacy/` were modified. No Git branch, commit, or phase completion tag
was created. See [the training guide](../TRAINING.md) and
[current project status](../PROJECT_STATUS.md).
