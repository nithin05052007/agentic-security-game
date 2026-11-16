# Official real-data setup proposal

The current bundled export cannot independently evaluate human detection: its
human annotations occur in one sequence. Before spending the full training
matrix on that limitation, official annotation metadata was inspected.

`outputs/verification/native-training/official-source-listings/human-coverage-assessment.json`
records human annotations across nine distinct official sequence IDs. This is a
metadata finding, not image/detector accuracy or a completed dataset conversion.
The metadata download log records 4,719,557 bytes and an enforced 6,000,000-byte
aggregate cap. The first bulk proposal was rejected by automatic approval review
for lacking an aggregate cap; the capped retry succeeded.

## Requested download scope

The [official host](https://lila.science/datasets/conservationdrones) links separate
real training and test image archives (about 2.1 GB and 1.6 GB). Download only those
two archives, with a combined hard cap of 4.5 GB, into a new project-local
`data/raw/birdsai-official/` directory. Do not download the much larger simulation
archive. Keep the existing `dataset/`, manifests, legacy files and results intact.

Record stable source URLs, HTTP metadata, actual bytes and SHA-256, with streaming
byte limits. Preserve partial-download failure records; never silently call a
partial archive complete. Validate archive members stay under the new destination
and enforce an extraction-size cap. Keep all files in this project.

## Conversion and protocol preparation

Read the original MOT annotations. Verify image/frame identifiers and dimensions;
map only the documented class/species categories. Human class labels take
precedence over a missing species identifier. Frames containing unmapped animal
species cannot silently turn into negative examples for the five-class task:
either exclude them with logged reasons or adopt an explicitly reviewed treatment.

Build a new dataset directory and manifest; retain whole-sequence separation and
independent human train/val/test support. Unknown/rare species support remains
explicit. Choose deterministic temporal sampling and limits before training, and
log all exclusions/counts. Never mix partial clips from one sequence across splits.
The custom split must disclose any difference from the dataset's original
TrainReal/TestReal partition. Existing pilots do not establish test independence
for this new corpus and cannot be used as its final checkpoints.

Only after data QA should the full matrix be launched against the new manifest.
Keep its detector/reference, seeds and resolutions fixed, and select downstream
settings on validation only. Source snapshots keep Git deferred as requested.

## Approval needed

**Approved by the human on 2026-10-25.** Acquisition is running through
`scripts/download_official_real.py --approved`, with streaming cap, length checks,
retained partials, stable URLs, ETags and observed SHA-256. The official server did
not supply Content-MD5 for the first archive, so do not claim independent digest
verification where no expected digest is available.

AGENTS.md rule 5 requires asking before downloads above 1 GB. SPEC §4 originally
assigns dataset acquisition to the human, so agent download of these two official
archives also needs explicit authorization. Necessary training/run time was
already authorized; this question is only about acquiring the missing image data.

## Fixed curation protocol

`configs/official_dataset.yaml` fixes the recipe before final fitting: retain at
most 100 frames per complete video, reserving a median eligible frame per observed
class before temporal-uniform sampling. Exclude complete frames with unknown
species/categories, invalid boxes, or dataset noise flags. This creates a curated
known-class/clean subset, changes prevalence, and must not be presented as the
unfiltered BIRDSAI benchmark. Preserve the original partition label in derivations.

The custom 70/15/15 target split is optimized over whole video groups with a fixed
seed and trial count. Human support must span at least three training videos and
two independent videos in each held-out split. Other sufficiently represented
classes must occur in all splits; single-video rare classes remain train-only.
If these constraints fail, the converter stops rather than relaxing them silently.

Original-label preflight subsequently found only two eligible clean lion sequence
groups (`0000000012`, `0000000359`), so lions cannot have three-way independent
support. The converter stopped on the earlier proposed lion requirement. The
mandatory independent classes are now human/elephant; generic constraints still
give every class with three videos all splits, two-video classes train/val, and
single-video classes train. Thus lion test AP remains unsupported, and this must
be reported. Original giraffe annotations span three eligible groups. Do not infer
original MOT class coverage from the separate Roboflow export's class counts.
Evidence: `outputs/verification/native-training/official-source-listings/curation-class-support.json`.

`scripts/run_phase1_pipeline.py` waits for the approved acquisition, extracts and
prepares the data, checks capacity on the new subset, then runs the configured
training/evaluation/report matrix. Per-run/global time limits are sized from the
validation-only capacity timing before fitting; no test score tunes the recipe.
`make data` prepares/verifies these downloaded official inputs; `make data-bundled`
retains the prior bundled-manifest operation.
