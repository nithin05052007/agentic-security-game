# Held-out detector evaluation

`make detector-eval` now invokes `asg.perception.evaluation`, using
`configs/detector_eval.yaml`. It evaluates one completed fit on the exact test
manifest recorded by the training runner. It does not compare unrelated test sets
or infer a causal leakage penalty. Historical top-level E1 artifacts remain historical.

Inspect the mandatory configuration without loading a detector:

```powershell
./venv-gpu/Scripts/python.exe -m asg.perception.evaluation --cfg job
```

Set `training_run` to a completed timestamp directory from the
[training runner](TRAINING.md). Supply the evaluation seed, maximum minutes, image
size, single device, confidence and NMS thresholds, batch size, workers, precision,
and maximum detections explicitly. High confidence truncates AP/PR evaluation;
review that threshold as part of the protocol. Keep `execute: false` to inspect
the plan. `make detector-eval EVAL_ARGS="..."` accepts Hydra overrides.

Default execution requires a clean committed revision. Explicit `source_snapshot`
mode is now authorized for this Git-deferred workspace: source bytes and a hashed
manifest are saved, with Git marked unavailable. The checkpoint hash, original
training configuration, manifest, images and labels must still match the saved
fit. Failed and time-limited partial training runs are rejected. Training and
evaluation revisions can differ, and both are recorded. These consistency checks
do not independently verify the initial checkpoint's pretraining data or establish
human-class test coverage. A one-epoch corrected-split BIRDSAI pilot has completed;
it does not establish the final model/seed/resolution comparison.

Each evaluation writes a timestamp directory under `results/E1/` with config, seed,
config hash, revision, environment, input snapshots, source artifact hashes, and
success/failure status. It records measured class AP/support, raw metric curves,
SDK per-image latency, and confusion counts when `plots: true`. Missing class
measurements and missing/nonfinite timings are `null`. Confusion matching uses the
installed SDK's IoU threshold, which is separate from NMS and AP thresholds.
SDK plots are diagnostic; publication exports are generated from saved arrays.

The deadline is cooperative at validation-batch boundaries and after validation.
It is not a hard process timeout. This entry point supports at most 30 minutes;
an expected longer evaluation needs a separately reviewed execution plan.

`make figures` now generates E1 tables and 300 DPI PNG/vector PDF exports only from
completed timestamp records with consistent provenance. It never substitutes
fixed scores, dataset percentages, or invented leakage bars. Each fit is labeled
as a single fit without between-seed confidence intervals. Standard COCO area AP
uses native-pixel boxes and area-ignore rules; source subsets use official
annotation membership. Synthetic-source AP has no support in this subset and
stays null. The final model/seed/resolution matrix remains unmeasured. No current qualified
records exist, so the command currently produces no new research figures.

The older later-phase generators remain available through the explicit
`--all-phases` Python CLI option for historical artifact inspection. They are
outside the current Phase 1 validation and must not establish current claims.

## Native SDK engineering check

```powershell
./venv-gpu/Scripts/python.exe scripts/check_training_sdk.py --device 0
```

This separate offline check generates artificial rectangles, snapshots them through
the production loader, fits one tiny epoch, verifies actual trainable-parameter
changes and finite losses, saves a checkpoint, and tests serialization of detector
metrics/confusion counts. It uses an existing local checkpoint and writes only
under `outputs/verification/native-training/`. The parent enforces a ten-minute
timeout; training also has a two-minute cooperative deadline. There is no Git
initialization or fabricated revision. Artificial-image scores are engineering
fixtures and provide no evidence of BIRDSAI accuracy or scientific improvement.
