# Detector training preparation

The Phase 1 runner is `asg.perception.training`. It prepares or executes one fit.
The full E1 comparison remains unmeasured on the corrected split. On 2026-10-25
the human authorized necessary training/run time and explicitly left Git deferred.
A one-epoch corrected-split BIRDSAI pilot completed; this is a runtime/integration
check and does not establish the final detector's accuracy.
The separate [native SDK check](DETECTOR_EVALUATION.md) fits artificial fixtures only.

## Inspect the configuration

From the project folder:

```powershell
./venv-gpu/Scripts/python.exe -m asg.perception.training --cfg job
```

This displays `configs/training.yaml` without constructing a detector or training.
Values marked `???` are mandatory. They deliberately do not select research
hyperparameters for you. Review the initial checkpoint, seed, epochs, resolution,
batch size, device, workers, AMP, augmentation, and time budget before filling them.
Use a checkpoint with reviewed pretraining provenance: restarting from the old
fine-tuned weights does not restore test independence.

`augmentation` must be an explicit mapping. An empty mapping delegates to the
installed SDK defaults; it does **not** disable augmentation. Actual SDK arguments
are saved for completed fits. Initial checkpoints must be local `.pt` files.

## Prepare a plan

After filling the reviewed settings, keep `execute: false` and run:

```powershell
./venv-gpu/Scripts/python.exe -m asg.perception.training
```

The dry run validates the manifest and paths, checks sequence separation, hashes
images/labels/checkpoint, and reports execution blockers. It does not construct a
model or create a training result directory. Hydra may write its own CLI logs
under `outputs/training-cli/`.

The input resolver uses the JSON sequence manifest, independently of older split
text exports or physical source-folder names. Duplicate manifest entries and
ambiguous file names fail. Every image needs a label file; explicitly annotated
background frames use empty label files. All configured paths stay within the
project/runtime root, and run outputs must be under `results/<experiment>/`.

## Execute only after review

Execution requires all of the following:

- The mandatory settings are filled and the compute/protocol choices are reviewed.
- Default `provenance_mode: git` requires a committed revision and clean tree.
  The human authorized proceeding with Git deferred: explicit `source_snapshot`
  mode instead archives source bytes and a hashed manifest, and marks Git
  unavailable. This is a disclosed deviation, not an invented commit identifier.
- A non-CPU device is explicitly selected and CUDA is available when requested.
- Expected runs above 30 minutes have explicit human approval, represented by
  `allow_long_run: true`. This flag must reflect actual approval. It does not grant
  the agent permission by itself. Approval also applies to the expected duration
  of an aggregate multirun, not just each individual fit.

Only then set `execute: true` in the reviewed configuration or pass that override:

```powershell
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) 'outputs/training-sdk'
./venv-gpu/Scripts/python.exe -m asg.perception.training execute=true
```

Alternatively, `make train` invokes this module and accepts Hydra overrides through
`TRAIN_ARGS`. Select an interpreter with, for example,
`make PYTHON=venv-gpu/Scripts/python.exe train`. GNU Make execution has not been
verified on this Windows machine; the Python CLI has been checked.

`max_minutes` is a cooperative deadline checked at SDK batch/epoch callbacks.
It preserves the requested epoch schedule instead of invoking the SDK's timed mode,
which can recalculate epoch counts. Setup, validation, saving, or a long batch can
overrun the deadline; it is not a hard process timeout. A returned SDK run that has
reached the deadline is recorded as `time_budget_reached`. Its last epoch can be
partial, so the runner does not claim a number of fully completed epochs.

## Run artifacts

Each executed fit creates a new timestamp directory under the configured result
root, containing:

- `config.yaml`: logical configuration, input fingerprints, resolved call arguments,
  and config hash. The hash covers canonical JSON of model/data settings and input
  hashes; execution toggles, approval flag, and runtime output location are excluded.
- `git_sha.txt`, `env.txt`, and `metrics.json`: revision, Python/platform/package
  versions, seed, config hash, run state, and returned validation metrics.
- Source-snapshot runs additionally write `source_manifest.json` and
  `source_snapshot.zip`, with their canonical `source_hash` in config/metrics.
  Runtime code, configurations, scripts and dependency declarations are captured.
  Changes to those inputs during the fit invalidate completion.
- `input_fingerprints.json` and `snapshot_fingerprints.json`: original and copied
  input hashes. Data and the initial checkpoint are copied inside the run so SDK
  caching or image repair does not modify canonical inputs.
- `dataset/`: isolated images, labels, split lists, and SDK YAML. Training uses the
  train list; validation uses val. The test split is not selectable as validation.
- `trainer_args.yaml`: actual SDK settings when a fit returns successfully.
- `fit/`: SDK logs and checkpoints, including the best checkpoint when saved.

Failures preserve `status: failed` and the error instead of presenting a completed
result. Input changes, snapshot changes, Git changes, missing checkpoints, and SDK
changes to requested batch/epoch/resolution settings invalidate completion.
Non-finite returned metrics become `null`.

Results and SDK artifacts remain ignored. They may contain dataset-derived images;
review licensing and content before explicitly adding selected figures to Git.

## Scope

This is a tested runner contract, not evidence of a completed training experiment.
The native CUDA fixture check additionally verifies actual weight updates and
checkpoint saving. The SDK treats `name=model` as a special sentinel, so the
runner uses `fit/` to preserve a predictable output directory.
The full Phase 1 model/seed/resolution matrix, E1 held-out evaluation, class/size and
source breakdowns, and current performance tables still require reviewed runs.
The dataset still lacks independent held-out human, dog, and giraffe sequences.
