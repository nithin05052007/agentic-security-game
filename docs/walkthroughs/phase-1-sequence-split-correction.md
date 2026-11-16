# Phase 1 Follow-up: Whole-Sequence Split Correction

**Status:** Implemented; subsequent CPU verification recorded in the [serving integrity follow-up](phase-7-serving-integrity.md)

## What changed

- Replaced frame and subsequence exceptions with a fixed, explicit assignment for all 19
  sequences in the bundled dataset. Sequence `0000000067` and rare-class sequences
  `0000000358` and `0000000371` each remain wholly in train.
- Corrected the zero-padded IDs for sequences `0000000351` and `0000000367`. The previous
  misspelling silently sent `0000000367` to train instead of its intended validation split.
- Removed the unused seed argument. The manifest now records the assignment unit and the
  complete sequence-to-split map; unknown or missing sequences fail explicitly.
- Changed leakage validation to reject overlap for every sequence, without exceptions, and
  added regression cases for the three previously special-cased sequence IDs.
- Regenerated `data/splits/manifest_v1.json` from the bundled filenames and fixed map.
  Current image counts are train 794, validation 170, test 121.
- Added notices that previous detector results and downstream claims use the former split
  and need rerunning before they are treated as results on the corrected data.

## Split limitations

The bundled dataset has 19 sequences. Giraffe labels occur only in sequence `0000000358`;
dog and human labels occur only in sequence `0000000371`. To prevent video leakage, both
sequences are assigned wholly to train. This means these rare classes are absent from the
held-out validation and test sequences. Whole-sequence integrity takes precedence over
forcing class presence into each split; metrics for these classes cannot be claimed on the
held-out splits without more independent sequences.

## Verification and provenance

- The sequence assignment was cross-checked against the 19 sequence IDs present in the
  bundled dataset directory; manifest counts sum to 1,085 images.
- The initial attempt selected an interpreter without `pandas`, so that attempt did
  not run the dataset loader or tests. The working `venv/` was located subsequently,
  and the CPU suite, leakage regressions, lint, and type checks were run there.
  The original manifest correction used the same fixed assignment and filenames.
- No corrected detector training or evaluation has been run.
- No files under `legacy/` were changed. The checkout has no `.git` metadata, so a phase
  branch or commit SHA is unavailable.

## Open work

- A portable dependency lock and clean-machine reproduction remain pending; the
  local environment verification does not establish them.
- Rerun E1 detector training/evaluation and detector-dependent experiments under the
  corrected manifest before using their existing metrics as current evidence.
- Obtain more independent sequences for rare classes before reporting held-out dog, human,
  or giraffe performance.
