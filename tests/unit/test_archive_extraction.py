"""Traversal and uncompressed-budget checks use tiny artificial archives."""

import zipfile

import pytest

from asg.data.archives import extract_zip, file_hash


def test_safe_extraction_records_actual_bytes(tmp_path):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("sequence/image.jpg", b"Synthetic file bytes")
    destination = tmp_path / "extracted"
    hashes, count = extract_zip(archive, destination, remaining_bytes=100)
    assert hashes["sequence/image.jpg"] == file_hash(destination / "sequence/image.jpg")
    assert count == len(b"Synthetic file bytes")


@pytest.mark.parametrize(
    "name",
    ["../escape.jpg", "/absolute.jpg", "C:/absolute.jpg", "folder\\..\\escape.jpg", "CON.txt"],
)
def test_archive_paths_cannot_escape_destination(tmp_path, name):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(name, b"fixture")
    with pytest.raises(ValueError, match="Unsafe|escaped"):
        extract_zip(archive, tmp_path / "extracted", remaining_bytes=100)
    assert not (tmp_path / "escape.jpg").exists()


def test_archive_budget_rejects_before_extracting(tmp_path):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("too_big", b"x" * 1000)
    with pytest.raises(ValueError, match="budget"):
        extract_zip(archive, tmp_path / "extracted", remaining_bytes=100)
    assert not (tmp_path / "extracted").exists()
