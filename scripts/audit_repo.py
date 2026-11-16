"""Audit repository files for legacy drift, possible secrets, and large files.

The scan describes workspace contents; it does not claim to know Git tracking
status and does not run the test suite.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git",
    ".hypothesis",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "venv",
    "venv-gpu",
}
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".json", ".md", ".env", ".sh"}
SECRET_PATTERN = re.compile(
    r"(?:api[_-]?key|password|bearer|secret)\s*[:=]\s*['\"][A-Za-z0-9_\-\.]{10,}['\"]",
    re.IGNORECASE,
)


def check_legacy() -> bool:
    """Compare every legacy Python source with its root-level original copy."""
    print("--> Checking legacy Python source hashes...")
    legacy_dir = ROOT / "legacy"
    if not legacy_dir.is_dir():
        print("ERROR: legacy/ directory is missing.", file=sys.stderr)
        return False

    files = sorted(path for path in legacy_dir.rglob("*.py") if "__pycache__" not in path.parts)
    if not files:
        print("ERROR: no legacy Python source files were checked.", file=sys.stderr)
        return False

    valid = True
    for legacy_file in files:
        original = ROOT / legacy_file.name
        if not original.is_file():
            print(f"ERROR: no root-level original for {legacy_file.relative_to(ROOT)}")
            valid = False
            continue
        legacy_hash = hashlib.sha256(legacy_file.read_bytes()).hexdigest()
        original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
        if legacy_hash != original_hash:
            print(f"ERROR: hash mismatch for {legacy_file.relative_to(ROOT)}")
            valid = False
        else:
            print(f"  [OK] {legacy_file.relative_to(ROOT)}: {legacy_hash[:12]}...")

    if valid:
        print(f"Checked {len(files)} legacy Python files; all matched root-level copies.")
    return valid


def scan_secrets() -> bool:
    """Scan repository text files for likely credential assignments."""
    print("\n--> Scanning repository text files for likely credentials...")
    findings = 0
    unreadable = 0
    for current, directories, filenames in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in SKIP_DIRS]
        for filename in filenames:
            path = Path(current) / filename
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as exc:
                print(f"ERROR: could not scan {path.relative_to(ROOT)}: {exc}")
                unreadable += 1
                continue
            for line_number, line in enumerate(lines, start=1):
                if SECRET_PATTERN.search(line):
                    print(
                        f"  [REVIEW] Possible credential in {path.relative_to(ROOT)}:{line_number}"
                    )
                    findings += 1
    print(f"Secret-pattern scan: {findings} possible matches; {unreadable} unreadable files.")
    return findings == 0 and unreadable == 0


def check_large_files(limit_mb: int = 50) -> list[tuple[Path, int]]:
    """Report large workspace files, excluding environments and named tool caches."""
    print(f"\n--> Reporting workspace files larger than {limit_mb} MB...")
    limit_bytes = limit_mb * 1024 * 1024
    large_files: list[tuple[Path, int]] = []
    for current, directories, filenames in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in SKIP_DIRS]
        for filename in filenames:
            path = Path(current) / filename
            try:
                size = path.stat().st_size
            except OSError as exc:
                print(f"WARNING: could not stat {path.relative_to(ROOT)}: {exc}")
                continue
            if size > limit_bytes:
                large_files.append((path, size))

    for path, size in sorted(large_files, key=lambda item: item[1], reverse=True):
        print(f"  {path.relative_to(ROOT)} ({size / (1024 * 1024):.2f} MB)")
    if not large_files:
        print("No workspace files exceeded the threshold.")
    return large_files


def main() -> int:
    """Run the audit and return nonzero when required checks fail."""
    legacy_ok = check_legacy()
    secrets_ok = scan_secrets()
    check_large_files()
    return 0 if legacy_ok and secrets_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
