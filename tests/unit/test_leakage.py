"""Unit test for dataset sequence-level split leakage check.

Asserts that train, validation, and test splits have zero overlap
at the image, base frame, and video sequence level.
"""

import json
from pathlib import Path

import pytest
from PIL import Image

from asg.data.leakage_check import check_split_leakage
from asg.data.splits import SEQUENCE_SPLITS, create_sequence_splits
from asg.utils.config import get_repo_root


def test_split_manifest_zero_leakage(tmp_path: Path):
    """Generate splits from synthetic JPEG fixtures, without local BIRDSAI data."""
    dataset_dir = tmp_path / "dataset"
    images = dataset_dir / "train/images"
    labels = dataset_dir / "train/labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for sequence in SEQUENCE_SPLITS:
        for frame in range(2):
            stem = f"{sequence}_0000000000_{frame:010d}"
            Image.new("RGB", (16, 16)).save(images / f"{stem}.jpg")
            (labels / f"{stem}.txt").write_text("3 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    test_manifest_file = tmp_path / "manifest.json"

    create_sequence_splits(dataset_dir, test_manifest_file)
    result = check_split_leakage(test_manifest_file)

    assert result["status"] == "PASSED"
    assert result["overlap_images"] == 0
    assert result["overlap_base_frames"] == 0
    assert result["overlap_sequences"] == 0
    assert result["train_count"] > 0
    assert result["val_count"] > 0
    assert result["test_count"] > 0


@pytest.mark.parametrize(
    "name",
    [
        "manifest_v1.json",
        "manifest_v2.json",
        "manifest_official_v1.json",
        "manifest_expanded_train_v1.json",
    ],
)
def test_committed_manifest_zero_leakage(name: str):
    """Verify every included sequence manifest without requiring dataset images."""
    root = get_repo_root()
    manifest_file = root / "data" / "splits" / name
    assert manifest_file.exists(), f"Manifest file {name} must exist"

    result = check_split_leakage(manifest_file)
    assert result["status"] == "PASSED"


@pytest.mark.parametrize("sequence_id", ["0000000067", "0000000358", "0000000371"])
def test_checker_rejects_sequence_overlap_for_all_sequence_ids(tmp_path: Path, sequence_id: str):
    """Regression: no sequence, including formerly exempt IDs, may span splits."""
    manifest_path = tmp_path / "leaking_manifest.json"
    images = [f"{sequence_id}_0000000001_000000000{idx}_jpg.rf.hash.jpg" for idx in (1, 2)]
    manifest_path.write_text(
        json.dumps(
            {
                "train_images": [images[0]],
                "val_images": [images[1]],
                "test_images": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Whole-sequence leakage"):
        check_split_leakage(manifest_path)
