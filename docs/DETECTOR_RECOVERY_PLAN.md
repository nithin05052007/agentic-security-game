# Focused detector recovery

The human explicitly requested better detector performance on 2026-10-26. This
reopens only detector improvement within the course project. It does not restart
the abandoned 18-fit matrix, the research roadmap or recurring automation.
Necessary training time was authorized earlier; this first fit has a 25-minute
cooperative budget. No new downloads or Git setup occur.

## Objective and evidence

The aspirational target is 90% mAP50 on the existing held-out detector split.
This is distinct from image-classification accuracy and is not promised. Report
mAP50:95, per-class AP, precision and recall alongside it. Never increase a number
by changing labels, selecting easy test frames, leaking sequence frames across
splits or relabelling confidence as accuracy.

Audit: outputs/detector-recovery/20261026T134653696028Z/audit.json. Invalid normalized
coordinates fail the audit, and no cross-split exact duplicate image was found.
At input 640, 2176/5844 training objects and 291/675 test objects have at least one
side below 16 pixels. The baseline's validation peak is at epoch 2 out of 22.
These observations motivate a higher-resolution conservative fine-tune but do
not establish a causal explanation of the poor held-out result.

## Candidate and selection

Use configs/detector_recovery.yaml: existing thermal checkpoint, 960 input, batch
4, eight epochs, frozen first ten layers, AdamW learning rate 0.0001, reduced
scale/translation and no mosaic. Retain the current whole-sequence split and all
prior artifacts. This is one planned candidate, not an unbounded metric search.

scripts/recover_detector.py audits first, then uses the existing provenance-checked
training runner. Source and configuration stay frozen during the fit. The candidate
qualifies for one new held-out evaluation only if its validation mAP50:95 exceeds
the baseline validation value. Time-limited partial fits do not become completed
runs. A failure or non-improvement remains logged. The default application model
is not changed automatically. Results determine the next step, not the requested
number.

Preflight: training/evaluation/leakage/official-preparation regression checks passed
before launch. The new helper and configuration lint checks passed. Git remains
human-deferred; source snapshots provide genuine provenance.

## Bounded second candidate

The human allowed up to 30 additional GPU minutes. First run ledger
outputs/detector-recovery/20261026T134836119769Z/state.json ended
candidate_not_selected: the stricter validation criterion did not improve, so
no new test evaluation occurred and no model was replaced.

The installed SDK transfers class-head rows by exact normalized names. Original
COCO person therefore did not match target human. A derived YOLO26s checkpoint
aliases only that name, with every parameter tensor verified identical after
reload. Record: results/detector_recovery_initialization/20261026_human_alias/metrics.json.
This is a hypothesis for better initialization, not an established cause of poor AP.

One capacity candidate uses configs/detector_recovery_capacity.yaml: six epochs,
960 input, batch 8, frozen backbone and learning rate 0.0002, with the same data
and selection rule. Fit budget 24 minutes leaves time for validation/conditional
held-out evaluation within the additional allowance. Do not launch further fits
under this allowance. Target 90% remains aspirational and unachieved.
