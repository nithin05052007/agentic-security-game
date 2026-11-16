# Expanded-training detector improvement

The human asked to continue toward stronger real detector performance, explicitly
allowed more time, and confirmed proceeding after a 1–2 hour estimate. This
supersedes the earlier one-hour submission deadline for this attempt. It authorizes
this one longer fit without resuming the old research matrix. No new data download,
Git setup, legacy edits or silent default-model replacement occurs.

## Data

Create a versioned dataset from the original official local archives. Keep every
original train/validation/test example and label intact. Add at most 200 clean,
positively annotated frames per already assigned training video. Do not add any
frame from a validation/test video. Verify original annotation/image hashes and
reject additional exact-image duplicates of held-out data. Retain the original
negative examples; exclude unlabeled additional frames rather than asserting that
they are background. Log selected source-frame hashes and measured class counts.

This expands temporal sampling within existing videos; it does not create more
independent training videos. The previous test split has been inspected, so new
external sequences would be required for a fresh generalization claim.

## Training and selection

Use configs/expanded_detector_training.yaml: the completed YOLO26s thermal weights,
960 input, batch 4, first two layers frozen, 12 epochs with patience 6, learning
rate 0.00005, reduced scale/translation and mild class-frequency weighting. The
90-minute cooperative fit budget is a maximum, not a promised runtime. Training
allows most feature layers to adapt, unlike the short frozen-backbone/head fits.

Run scripts/run_expanded_detector.py --execute. It prepares/verifies the dataset,
trains one candidate, and evaluates a completed candidate only if validation
AP50:95 improves over the existing YOLO26s value on the unchanged validation set.
The pipeline records source snapshots, configs, genuine seeds and metrics. A
budget-limited partial fit is not called complete. Do not duplicate this process
or modify source/configuration while a frozen stage runs.

Aspirational target: 90% test mAP50. This remains unachieved and is not guaranteed.
No training score, confidence threshold or synthetic capture rate substitutes for
held-out AP. Preserve all negative results and the precision/recall trade-off.

## Checks

New expansion regressions cover held-out byte identity, whole-video membership,
noise exclusion, source corruption, path escape and no-overwrite behaviour.
Existing training/evaluation/leakage tests passed. Ruff and mypy pass for the new
module. Full regression checks precede the real run.
