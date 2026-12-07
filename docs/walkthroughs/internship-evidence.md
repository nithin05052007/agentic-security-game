# Internship evidence walkthrough — 7 December 2026

The approved cleanup and focused-evidence plan is recorded in [the implementation plan](../portfolio/IMPLEMENTATION_PLAN.md).

## Changes and measured checks

- Added `types-PyYAML` to development dependencies, resolving the missing-stub failure from the last GitHub CI run.
- Verified 305 CPU tests passed, with one expected skip for unavailable historical results. Ruff lint/format and mypy passed.
- Ran 400 episodes under the predeclared paired-seed protocol; all conditions and raw records are preserved in [the evidence directory](../evidence/planning-20261207/README.md).
- Replaced the front-page portfolio claims with the current evidence, runnable commands, failure findings and interview guidance.
- Preserved the legacy source and historical research overview/status. No claim that the old full research roadmap is complete.

The reactive policy has the highest mean protection in all four measured conditions. The belief policy's mean matches between the two noise levels in this run; historical low-quality perception/calibration is a limitation, not evidence of robust perception. Do not retune on these evaluation seeds.

## Provenance and reproducibility

The experiment records its parent Git SHA, dirty state, config/source/calibration SHA-256 values, package versions and all episodes. Hashes identify the exact measured source; the parent SHA alone does not capture the uncommitted follow-up. The measured runner is preserved alongside the evidence before later documentation changes.

The Windows environment snapshot is not a cross-platform hash lock. A local CI-equivalent pass does not establish a remote Actions pass. Docker and concurrent API isolation remain separate checks. The [new detector pilot](../evidence/human-pilot-20261207/README.md) documents weak performance after data reconstruction.

## Deleted data recovery

The user confirmed the original folder was deleted and requested recovery. A new downloader restores only frame names in the committed whole-sequence manifest from official unzipped LILA storage, with an aggregate 900 MB cap. Original MOT labels are converted through the existing tested parser. It does not download full archives, alter the split or recover the lost trained weights. Dataset assets remain excluded from Git.
