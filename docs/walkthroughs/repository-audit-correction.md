# Repository Audit Reliability Correction

## What changed

- Legacy integrity checks now recurse over Python source files, ignore generated `__pycache__` bytecode, and fail when a root-level comparison file is missing or differs.
- Secret scans report unreadable files and possible matches instead of silently continuing.
- Large-file output now describes workspace files and makes no claim about Git tracking, which this checkout cannot determine.
- Added `make audit` and wired the audit into CI.
- Added regression tests for missing and matching legacy originals.

## What was checked

The audit checked 12 legacy Python sources against root-level copies; all matched. The repository text scan found zero potential credential matches and no unreadable files. It reported the workspace archive `BIRDSAI.v4i.yolo26.zip` at 52.12 MB for review.

## Verification

- `scripts/audit_repo.py`: passed with the results above.
- `tests/unit/test_repo_audit.py`: 2 passed.
- Ruff lint and formatting checks passed for the changed Python files.

## Scope and risk

The scanner is heuristic and cannot certify the absence of secrets. The large-file report covers workspace contents after excluding virtual environments and caches; it does not identify Git-tracked files.
