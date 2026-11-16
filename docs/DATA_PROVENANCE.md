# Corrected subset provenance and class coverage

The corrected bundled-subset manifest is `data/splits/manifest_v2.json`. The prior
`manifest_v1.json` is preserved for existing artifacts and the initial one-epoch
pilot; do not evaluate that pilot as independent of the new test split.

The official [dataset host](https://lila.science/datasets/conservationdrones)
separates TrainReal, TrainSimulation and TestReal annotations. Captured directory
listings and their response hashes are recorded in
`data/metadata/birdsai_sequence_sources.json`, reproducible with
`scripts/build_source_metadata.py`. The raw small listings are retained under
`outputs/verification/native-training/official-source-listings/`.

Every bundled sequence maps to the real-data directories. The previous
`sequence_id >= 300` rule was false: the author's
[README](https://raw.githubusercontent.com/exb7900/BIRDSAI/master/README.md)
explicitly places sequence `0000000371` under Real. Unknown IDs now stay unknown.
There are no synthetic-source images in the bundled subset, so synthetic AP
cannot be measured from it. No image archives were downloaded for this metadata check.

The logged audit is
`results/E1_data/20261025T091429062515Z/metrics.json`, with config, environment,
input hashes and archived source beside it. It measured 1,085 images and 2,370
annotations over 19 sequences, all mapped to real data. V2 has 748 train, 170 val,
and 167 test images. The data parser uses measured JPEG dimensions and rejects
invalid files rather than inventing object areas from guessed image sizes.

Sequence `0000000055` moved intact from train to test. The previous assignment
left test without any lions even though three independent lion sequences exist.
V2 gives elephant/lion annotation support in each split. Human/dog occur only in
sequence `0000000371`, and giraffe only in `0000000358`, so independent held-out
coverage for those classes remains unavailable. Whole-sequence boundaries are
preserved; no images were duplicated or moved in the source dataset.

Run `scripts/audit_dataset.py` for a new deterministic measured record. The source
archive/hash replaces an unavailable Git revision only under the human's explicit
authorization; it does not retroactively repair older artifact provenance.
No new detector score or calibration claim follows from these data corrections.
