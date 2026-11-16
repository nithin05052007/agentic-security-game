# Final deadline-bounded detector attempt

The human requested another improvement attempt and set at most one hour total,
including time needed for PPT preparation. Target 90% refers to held-out mAP50,
not training accuracy, confidence or runtime efficiency. It is not guaranteed.

A validation-only small-object diagnostic compared full-frame and overlapping
crop inference using the same COCO evaluator on the same 400 validation images.
Record: results/tiled-validation/20261026T143308895936Z/metrics.json.
Validation mAP50 changed from 27.25% to 27.86%. This small change is not a new
held-out test score and cannot be compared directly with SDK integration metrics.
Original diagnostic source snapshots remain archived; helper lint was corrected
after its completed run without changing its recorded results.

One classification-head fit is authorized within a 12-minute cooperative fit
budget. Use configs/detector_head_recovery.yaml and scripts/recover_detector.py
with --baseline-run results/detector_recovery_capacity_training/20261026T141203832810Z.
It starts from the completed YOLO26s checkpoint, freezes feature layers 0–22 and
both head box-regression branches, and adapts classification branches with SDK
class-frequency weighting. The aim is to test class prediction while preserving
box-regression parameters. Predictions can still change when class scores change.

Source and configuration remain frozen during fitting. Current log:
outputs/verification/native-training/detector-head-recovery-20261026.log.
Ledger: outputs/detector-recovery/20261026T143619584917Z/state.json.
This fit must beat the current YOLO26s validation AP50:95 (17.447%) before a new
held-out evaluation. Do not relabel a partial fit as complete. Do not start any
further fits under this deadline. Preserve the existing splits, models and reports.

No output yet establishes 90%. The default application checkpoint stays unchanged
until evidence supports a deliberate update, including the recall trade-off.


## Completion

The head-only fit and conditional evaluation completed. Validation mAP50:95 was
17.609% versus 17.447% for its starting checkpoint. Held-out SDK mAP50 was 11.42%,
mAP50:95 3.81%, precision 21.43%, recall 18.89%, and F1 20.08%. Test AP was slightly
below the previous capacity checkpoint. The 90% target remains unmet. No further
training is running or authorized under this deadline, and the default was preserved.
Evaluation: results/detector_recovery_evaluation/20261026T144630498062Z/metrics.json.
The final PPT content reports all three completed checkpoints rather than selecting
an inflated training or validation number.
