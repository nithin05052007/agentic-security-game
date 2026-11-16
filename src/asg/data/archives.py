"""Bounded project-local extraction of approved dataset archives (SPEC §4)."""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


def file_hash(path: Path) -> str:
    """Hash an input file without loading it into memory (SPEC §10)."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _member_target(destination: Path, member: zipfile.ZipInfo) -> Path:
    name = PurePosixPath(member.filename.replace("\\", "/"))
    if name.is_absolute() or ".." in name.parts or any(":" in part for part in name.parts):
        raise ValueError(f"Unsafe archive member: {member.filename}")
    if any(PureWindowsPath(part).is_reserved() for part in name.parts):
        raise ValueError(f"Unsafe reserved device name in archive: {member.filename}")
    if stat.S_ISLNK(member.external_attr >> 16):
        raise ValueError(f"Archive symlink is not allowed: {member.filename}")
    target = (destination / Path(*name.parts)).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise ValueError("Archive member escaped its extraction directory")
    return target


def extract_zip(
    archive: Path,
    destination: Path,
    *,
    remaining_bytes: int,
) -> tuple[dict[str, str], int]:
    """Extract one ZIP with path, duplicate and aggregate-size checks (SPEC §4).

    Args:
        archive: Existing approved input archive.
        destination: New directory inside the caller's approved data area.
        remaining_bytes: Remaining uncompressed byte budget across all archives.

    Returns:
        File hashes relative to destination and actual uncompressed byte count.
    """
    if destination.exists():
        raise ValueError("Refusing to overwrite an existing extraction directory")
    hashes = {}
    actual = 0
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        if sum(member.file_size for member in members) > remaining_bytes:
            raise ValueError("Archive exceeds the remaining extraction-size budget")
        targets = [_member_target(destination, member) for member in members]
        destination.mkdir(parents=True)
        for member, target in zip(members, targets, strict=True):
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            count = 0
            with zipped.open(member) as source, target.open("xb") as output:
                while block := source.read(1024 * 1024):
                    count += len(block)
                    actual += len(block)
                    if count > member.file_size or actual > remaining_bytes:
                        raise ValueError("Extraction stream exceeded its declared budget")
                    output.write(block)
                    digest.update(block)
            if count != member.file_size:
                raise ValueError("Extracted member differs from its declared size")
            hashes[target.relative_to(destination).as_posix()] = digest.hexdigest()
    return hashes, actual


def extract_official_archives(raw_dir: Path, *, max_bytes: int) -> dict[str, Any]:
    """Verify approved download records and extract without touching older data.

    Args:
        raw_dir: Approved project-local download directory.
        max_bytes: Explicit total extraction cap, including nested image ZIPs.

    Returns:
        Timestamp extraction directory and a per-file integrity inventory.
    """
    state = json.loads((raw_dir / "download_state.json").read_text(encoding="utf-8"))
    if state["status"] != "downloaded":
        raise ValueError("Both official archives must finish downloading before extraction")
    names = {"conservation_drones_train_real.zip", "conservation_drones_test_real.zip"}
    if set(state["archives"]) != names:
        raise ValueError("Download record must contain exactly the approved real-data archives")
    for name, record in state["archives"].items():
        if record["status"] != "completed" or file_hash(raw_dir / name) != record["sha256"]:
            raise ValueError(f"Downloaded archive changed or is incomplete: {name}")
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = (raw_dir / "extracted" / identity).resolve()
    if not destination.is_relative_to(raw_dir.resolve()):
        raise ValueError("Extraction destination escaped the approved raw-data directory")
    record_path = raw_dir / "extraction_state.json"
    record = {
        "status": "extracting",
        "destination": str(destination),
        "max_bytes": max_bytes,
        "archive_sha256": {name: data["sha256"] for name, data in state["archives"].items()},
        "files": {},
        "extracted_bytes": 0,
    }
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for name in sorted(names):
            subdir = destination / Path(name).stem
            hashes, count = extract_zip(
                raw_dir / name, subdir, remaining_bytes=max_bytes - record["extracted_bytes"]
            )
            record["files"].update(
                {
                    str(Path(subdir.name) / path).replace("\\", "/"): digest
                    for path, digest in hashes.items()
                }
            )
            record["extracted_bytes"] += count
        # Some releases store per-sequence ZIPs. Expand at most two nested levels,
        # preserving each ZIP and counting both compressed and expanded contents.
        expanded = set()
        for _ in range(2):
            pending = sorted(path for path in destination.rglob("*.zip") if path not in expanded)
            if not pending:
                break
            for archive in pending:
                subdir = archive.with_name(archive.stem + "_unpacked")
                hashes, count = extract_zip(
                    archive, subdir, remaining_bytes=max_bytes - record["extracted_bytes"]
                )
                record["files"].update(
                    {
                        (subdir / path).relative_to(destination).as_posix(): digest
                        for path, digest in hashes.items()
                    }
                )
                record["extracted_bytes"] += count
                expanded.add(archive)
        if any(path not in expanded for path in destination.rglob("*.zip")):
            raise ValueError("Unexpected deeply nested archives; review before expanding further")
        record["status"] = "extracted"
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
