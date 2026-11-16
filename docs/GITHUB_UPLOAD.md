# GitHub source upload

The public scope is the classroom demo and research source, with research
limitations preserved. MIT was explicitly confirmed on 2026-11-16 for project
source. Third-party dependencies and BIRDSAI data retain their own terms.

## Included and excluded

Upload source, tests, configurations, split manifests, documentation, CI and
license files. Use Git's ignore rules, not a drag-and-drop upload of this working
folder. `.gitignore` excludes environments, datasets, weights, raw run logs,
credential files, scratch work, sample images, presentation binaries and submission
archives. Those local assets have not been approved for redistribution.

The portable classroom demo starts with:

```powershell
python scripts/run_semester_demo.py
python scripts/check_semester_demo.py
```

The original algorithm lab uses the standard library. Exact SSE and vision modes
need additional dependencies; thermal replay needs local data and weights. See
[the demo guide](../DSA_START_HERE.md) and [README](../README.md).

## Before publishing

1. Choose the real GitHub owner/repository and review public authorship metadata.
   `CITATION.cff` uses the package's existing team attribution and version; no
   repository URL or release date is invented.
2. Initialize Git only when ready, review `git status --short` and
   `git diff --cached --stat`, and inspect every staged file before committing.
   Never force-add excluded assets without a separate redistribution review.
3. Run the commands in the CI workflow. Inspect GitHub Actions after the first
   authorized push; a local pass does not establish remote CI success.
4. Add the actual repository URL to citation metadata after creation. Tag a
   release only for the scope actually completed; Phase 8 research acceptance is
   not complete.

The initial preparation did not initialize or publish Git. The human subsequently
authorized Git initialization and upload to `nithin05052007/agentic-security-game`.
The repository was created as private; its URL is recorded in `CITATION.cff`.
No research phase completion or scientific validation is implied by publication.

## Reproducibility limits

- Source-only verification uses the existing local Python environment, not a
  freshly resolved dependency installation or a fresh Git clone.
- Dependency ranges remain; a portable dependency lock is still pending.
- Docker execution and Linux CI need independent verification.
- Results paths in research reports refer to excluded local artifacts. Historical
  figures are not independently substantiated by this source upload. Corrected
  calibration/planning experiments and publication acceptance remain deferred.
- Secret-pattern scanning is a heuristic, not proof that no sensitive material
  exists. Dataset licenses do not become MIT through this repository license.

See the [audit walkthrough](walkthroughs/github-readiness.md) for actual checks.
