"""Official source metadata regressions; large numeric IDs are not synthetic proof."""

import pytest
from PIL import Image

from asg.data.birdsai import load_dataset_records, parse_filename
from asg.data.sources import load_source_lookup
from asg.utils.config import get_repo_root


def test_official_real_sequence_above_300_is_not_synthetic():
    lookup = load_source_lookup()
    assert lookup["0000000371"] == "real"
    assert lookup["0000000358"] == "real"
    assert lookup["0000000612"] == "synthetic"
    assert parse_filename("0000000371_0000_0001.jpg")["is_synthetic"] is False
    assert parse_filename("9999999999_0000_0001.jpg")["source_type"] == "unknown"


def test_dataset_never_guesses_image_dimensions(tmp_path):
    image = tmp_path / "train/images/0000000371_0000_0001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"Corrupt unit-test image")
    with pytest.raises(ValueError, match="Invalid JPEG"):
        load_dataset_records(tmp_path)
    Image.new("RGB", (80, 60)).save(image)
    images, _ = load_dataset_records(tmp_path)
    assert images.iloc[0]["width"] == 80
    assert images.iloc[0]["height"] == 60


def test_splittable_classes_have_support_in_each_logical_split():
    """A whole-sequence split must not strand test support when three videos exist."""
    import json

    from asg.data.leakage_check import check_split_leakage

    manifest = json.loads((get_repo_root() / "data/splits/manifest_v2.json").read_text())
    assert (
        check_split_leakage(get_repo_root() / "data/splits/manifest_v2.json")["status"] == "PASSED"
    )
    per_sequence = manifest["sequence_class_counts"]
    classes = {name for counts in per_sequence.values() for name in counts}
    for name in classes:
        sequences = [seq for seq, counts in per_sequence.items() if counts.get(name, 0) > 0]
        if len(sequences) >= 3:
            assert {manifest["sequence_splits"][seq] for seq in sequences} == {
                "train",
                "val",
                "test",
            }


def test_primary_profile_has_no_sequence_leakage_and_preserves_human_independence():
    import json

    import yaml

    from asg.data.leakage_check import check_split_leakage

    root = get_repo_root()
    profile = yaml.safe_load((root / "configs/data.yaml").read_text())
    manifest_path = root / profile["manifest"]
    assert check_split_leakage(manifest_path)["status"] == "PASSED"
    manifest = json.loads(manifest_path.read_text())
    sequences = [
        seq
        for seq, counts in manifest["sequence_class_counts"].items()
        if counts.get("human", 0) > 0
    ]
    if len(sequences) >= 7:
        for split, minimum in (("train", 3), ("val", 2), ("test", 2)):
            assert sum(manifest["sequence_splits"][seq] == split for seq in sequences) >= minimum
