# Approved-scope Phase 1 execution

## Approved reduction on 2026-10-25

The human explicitly selected: "Finish Phase 1 sooner using the three completed
YOLO26n/640 runs; document omitted comparisons." This supersedes the full matrix
requirement below. Seeds 17, 29 and 43 are complete and must retain their original
training/source/input provenance. Stop the remaining comparisons, preserving
completed 960px and interrupted artifacts. Fix the primary cell at YOLO26n/640
by scope decision; choose its representative seed on validation before test.
Evaluate those three checkpoints on the untouched whole-sequence test split,
report seed variation without population/significance claims, and generate E1
tables/figures. YOLO26s, YOLO11n and the complete resolution comparison are omitted.
Original Phase 1 task 3 remains incomplete under its original requirements;
completion must be described as the human-approved reduced Phase 1 scope.

## Original full comparison protocol (retained for provenance)

The human authorized completing the work, leaving Git deferred, and taking the
time needed for training/runs on 2026-10-25. This records concrete execution choices
before the full comparison starts; it does not imply measured improvement.

1. Preserve the earlier one-epoch pilot and manifest v1. It measured integration
   and runtime and must not become a final model or an independent v2 test result.
2. Preserve bundled manifest v2 and its audit, but use the newly verified official
   data profile in `configs/data.yaml` for final fits. The curated original-label
   corpus has independent human support in every split. Dog remains train-only;
   lions have two eligible sequence groups and therefore train/val support only.
   Original MOT counts must not be inferred from the separate Roboflow export.
   See `results/E1_official_data/20261025T111254022290Z/metrics.json`.
3. Download the official initial YOLO26n, YOLO26s and YOLO11n detection checkpoints
   to `data/weights/initial/`. Record source URLs, bytes and SHA-256 in
   `data/metadata/initial_checkpoints.json`. These are the families specified by
   [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26) and
   [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11).
   GitHub's release API was rate limited: hashes are observed download hashes,
   not independently verified vendor digests. Do not overwrite original weights.
4. Check the largest planned configuration with one bounded capacity pilot:
   YOLO26s, 960 pixels, batch 4, AMP, corrected split. Inspect actual precision,
   memory and timing before committing to the matrix. This passed again on the
   expanded corpus: `results/E1_capacity_official/20261025T111338354567Z/metrics.json`.
5. The final comparison uses each initial model at 640 and 960 pixels, each with
   seeds 17, 29 and 43. `configs/training_e1.yaml` fixes the shared optimizer,
   augmentation, epoch and stopping settings. Use up to 100 epochs, with validation
   early stopping after 20 epochs without improvement and a per-run cooperative
   initial maximum of 360 minutes. Expanded-data capacity timing may increase the
   explicit per-run/global caps before the matrix begins. These are planned
   protocol settings, not measurements.
   AMP is requested to fit the laptop GPU; record its effective value. Geometric
   augmentation is shared; color/brightness jitter is disabled for thermal data.
   The running matrix has a 360-minute cap per fit and a 132-hour global operational
   cap, sized before execution; these are limits, not promised runtime.
6. Save every failure or partial run. Never silently shrink resolution, batch size
   or epoch count to make a comparison pass. A hard worker timeout must also be
   logged. Completed runs can be reused only after checkpoint/input/source checks.
7. Pick the downstream model family/resolution using validation performance across
   seeds, preserving seed variation and compute differences. Test results must not
   choose the model or tune the protocol. Evaluate all reported completed fits
   through the provenance-checked E1 runner after the protocol is frozen.
8. Generate E1 tables/figures from saved records, including class support, source
   support, raw PR/confusion data and COCO area AP. Missing source/class support
   stays null. Three training seeds are not the simulation protocol's 20 seeds;
   the latter applies to later simulation experiments.

Source snapshots archive exact code/configuration/dependency declarations. The
source must stay unchanged during an individual fit; later evaluation may use
updated code while verifying the fit's archived source independently. Leave all
Git metadata untouched. No phase is marked complete until its acceptance criteria
and walkthrough are satisfied; current work remains Phase 1.
