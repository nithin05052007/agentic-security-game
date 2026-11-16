# GitHub readiness walkthrough — 2026-11-16

## Scope and approval

The human approved a bounded source-upload cleanup and selected MIT. This covers
the repository-audit portion of Phase 8, not completion of that research phase.
No training, experiments, Git initialization, commits, push or PR were requested
or performed. Legacy sources remain untouched.

## Changes

- Added exclusions for credentials and local unreviewed media/work products.
  Generated YOLO split exports with absolute paths are excluded; JSON sequence
  manifests remain included.
- Recorded MIT in SPEC decision D8 and aligned citation version/team attribution
  with package metadata, removing the placeholder repository URL/release date.
- Removed the historical performance table from the README, retaining links and
  explicit limits on available evidence.
- Converted machine-local links to relative source links or labeled local artifact
  paths so absent data/weights/results do not break the public documentation.
- Fixed missing type information in classroom response helpers and formatted the
  three files reported by Ruff. No solver or belief algorithm was changed.
- Explicitly classified Ultralytics as a third-party import and normalized its
  import ordering so Ruff gives the same result with or without local run folders.
- Replaced a private-dataset dependency in the split-generation test with synthetic
  JPEG fixtures and checked every included manifest for sequence leakage. The
  historical-results reconciliation test explicitly skips when its excluded local
  summary is absent; it still validates the raw artifacts when that summary exists.

## Verification

Verification logs and a hashed source manifest are stored locally under
`outputs/github-readiness/`. These are engineering checks, not research results;
there is no Git SHA because this workspace has not been initialized as a repository.
The source-only copy excludes everything matched by `.gitignore` and is tested
using the existing local CPU environment. It is not a new dependency installation.

Final check outcomes are recorded in `outputs/github-readiness/summary.json`.
Logs include lint, format, types, local documentation links, legacy hash comparison,
credential-pattern scan, large-file audit, portable demo checks and CPU tests.

## Remaining risks and questions

Choose the actual GitHub repository location and review public team attribution
before publication. Remote CI, Docker, dependency locking, redistribution of
research artifacts and remaining scientific acceptance criteria are not established.
See [the upload checklist](../GITHUB_UPLOAD.md). No phase completion tag is warranted.
