# Detector recovery results

Two new fits completed. The conservative warm-start candidate failed the validation selection rule. The larger YOLO26s candidate improved validation mAP50:95 from 0.1657208451 to 0.1744702383 and qualified for one held-out test evaluation.

**The requested 90% mAP50 target was not reached.**

| Held-out metric | Original YOLO26n | New YOLO26s |
|---|---:|---:|
| mAP50 | 8.06% | 11.52% |
| mAP50_95 | 3.22% | 3.97% |
| precision | 10.31% | 23.38% |
| recall | 21.67% | 17.92% |
| f1_score | 13.97% | 20.29% |

Human AP50 increased from 2.11% to 4.92%; human AP50:95 increased from 0.79% to 2.07%. Precision and AP improved while recall decreased. These are weak results, not a reliable poacher detector.

The same 400-image whole-sequence held-out split was retained. No test examples entered training, and no class labels or metrics were changed to inflate results. The test set has already been examined during project development, so further claims of generalization require a genuinely new external test set.

The human allowed up to 30 additional GPU minutes. The second fit completed six epochs within that limit. No further fits were started. Git stays deferred; genuine source/checkpoint/data hashes are recorded.

The dataset has substantial small-target difficulty and limited independent sequences. The name-alias initialization was checked tensor-for-tensor, but this two-candidate exercise does not isolate its causal contribution from model capacity, resolution and training changes.

The default demo model was not automatically replaced: the new model has lower recall, and overall AP remains poor. Both checkpoints and all historical reports are preserved.

## Records

- First candidate: outputs/detector-recovery/20261026T134836119769Z/state.json
- Selected candidate: outputs/detector-recovery/20261026T141139872969Z/state.json
- New evaluation: results/detector_recovery_evaluation/20261026T142056936709Z/metrics.json
- New weights: results/detector_recovery_capacity_training/20261026T141203832810Z/fit/weights/best.pt
- Initialization mapping: results/detector_recovery_initialization/20261026_human_alias/metrics.json

## Validation

Relevant training/evaluation/leakage/official-data regression tests passed before the fits. The recovery and result-export helpers pass Ruff. No changes occurred to the core solver or detector library. One failed image-report export attempt was retained in its earlier output folder and corrected before producing the final report.
