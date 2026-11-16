"""Content-addressed source snapshots when the human defers Git (SPEC §10 deviation)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


def source_manifest(root: Path) -> dict[str, str]:
    """Hash runtime code, configurations, helper scripts and dependency declarations.

    Args:
        root: Project directory. No repository metadata is created or changed.

    Returns:
        Sorted project-relative paths and SHA-256 hashes.
    """
    files = set()
    for folder, pattern in (
        ("src", "**/*"),
        ("configs", "**/*.yaml"),
        ("scripts", "*.py"),
        ("requirements", "*.txt"),
        ("data/metadata", "*.json"),
    ):
        for path in (root / folder).glob(pattern):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and not any(part.endswith(".egg-info") for part in path.parts)
            ):
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Source snapshots cannot follow paths outside the project")
                files.add(path)
    for name in ("pyproject.toml", "Makefile", "Dockerfile"):
        if (root / name).is_file():
            files.add(root / name)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }


def source_hash(manifest: dict[str, str]) -> str:
    """Return the canonical manifest digest used instead of an invented Git SHA."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def save_source_snapshot(root: Path, run_dir: Path, manifest: dict[str, str]) -> None:
    """Save immutable-by-hash source bytes and verify their expected content.

    Args:
        root: Project directory.
        run_dir: Existing run directory for source_manifest.json/source_snapshot.zip.
        manifest: Previously recorded source content hashes.
    """
    if not manifest:
        raise ValueError("Source snapshot cannot be empty")
    with zipfile.ZipFile(run_dir / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative, expected in manifest.items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Source snapshot path escaped the project")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(f"Source changed while copying: {relative}")
            archive.writestr(relative, data)
    (run_dir / "source_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def verify_source_snapshot(run_dir: Path, expected: str) -> None:
    """Reject an incomplete or changed source archive without extracting it."""
    manifest = json.loads((run_dir / "source_manifest.json").read_text(encoding="utf-8"))
    if not manifest or source_hash(manifest) != expected:
        raise ValueError("Source manifest hash does not match the recorded run")
    with zipfile.ZipFile(run_dir / "source_snapshot.zip") as archive:
        if sorted(archive.namelist()) != sorted(manifest):
            raise ValueError("Source snapshot file list differs from its manifest")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Source snapshot changed: {name}")
