# Documentation Link Check

## What changed

- Replaced the placeholder `make docs` command with a standard-library Markdown local-link checker.
- Added the checker to CI.
- Fixed six absolute `file:///d:/...` references in the Phase 6b walkthrough so links work from the repository checkout on any machine.

## What was checked

The script scanned 49 root and `docs/` Markdown files and found no missing local file links. External URLs and heading fragments are outside its scope.

## Verification

- `python scripts/check_docs.py`: passed.
- Ruff lint and formatting checks for `scripts/check_docs.py`: passed.
- `py_compile` for the script: passed.

## Deviations and risks

This is a link-integrity check, not a rendered documentation build. It does not validate external links, heading anchors, or Markdown rendering.
