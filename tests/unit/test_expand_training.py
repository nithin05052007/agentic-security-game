"""Expansion must preserve original split membership, labels and source provenance."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from asg.data.expand_training import expand_training


def fixture(root: Path) -> dict:
    (root / "pyproject.toml").write_text("[project]\nname='expansion-fixture'\n")
    base = root / "data/processed/base/train"
    (base / "images").mkdir(parents=True)
    (base / "labels").mkdir()
    manifest = {"assignment_unit": "sequence_id", "dataset_dir": "data/processed/base"}
    for seq, split in enumerate(("train", "val", "test"), 1):
        name = f"{seq:010d}_0000000000_0000000000.jpg"
        Image.new("RGB", (20, 20), (seq * 50, 10, 20)).save(base / "images" / name)
        (base / "labels" / f"{Path(name).stem}.txt").write_text("3 .5 .5 .2 .2\n")
        manifest[f"{split}_images"] = [name]
    split_path = root / "data/splits/base.json"
    split_path.parent.mkdir(parents=True)
    split_path.write_text(json.dumps(manifest))
    raw = root / "data/raw/official"
    extracted = raw / "extracted"
    (extracted / "images").mkdir(parents=True)
    (extracted / "annotations").mkdir()
    csv = extracted / "annotations/0000000001_0000000000.csv"
    csv.write_text("1,1,2,2,4,4,1,0,0,0\n2,1,2,2,4,4,0,1,0,0\n3,1,2,2,4,4,1,0,0,1\n")
    for seq, frame, colour in [(1, 1, 30), (1, 2, 80), (1, 3, 130), (2, 1, 180)]:
        Image.new("RGB", (20, 20), (10, colour, 20)).save(
            extracted / f"images/{seq:010d}_0000000000_{frame:010d}.jpg"
        )
    inventory = {
        path.relative_to(extracted).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in extracted.rglob("*")
        if path.is_file()
    }
    (raw / "extraction_state.json").write_text(
        json.dumps({"status": "extracted", "destination": str(extracted), "files": inventory})
    )
    return {
        "base_manifest": "data/splits/base.json",
        "raw_dir": "data/raw/official",
        "dataset_dir": "data/processed/expanded",
        "manifest": "data/splits/expanded.json",
        "output_root": "results/expansion",
        "max_additional_per_sequence": 10,
        "animal_species_to_yolo": {1: 1, 2: 4, 3: 2, 4: 0},
    }


def test_expansion_adds_only_clean_training_video_frames_and_preserves_heldout(tmp_path):
    config = fixture(tmp_path)
    result = expand_training(config, tmp_path)
    assert result["status"] == "completed"
    assert result["added_training_images"] == 2
    assert result["split_counts"] == {"train": 3, "val": 1, "test": 1}
    base = json.loads((tmp_path / config["base_manifest"]).read_text())
    expanded = json.loads((tmp_path / config["manifest"]).read_text())
    for split in ("val", "test"):
        assert expanded[f"{split}_images"] == base[f"{split}_images"]
        for name in base[f"{split}_images"]:
            for subdir, filename in [("images", name), ("labels", Path(name).stem + ".txt")]:
                assert (
                    tmp_path / "data/processed/base/train" / subdir / filename
                ).read_bytes() == (
                    tmp_path / "data/processed/expanded/train" / subdir / filename
                ).read_bytes()
    assert all(name.startswith("0000000001_") for name in expanded["train_images"])
    assert not any(name.endswith("0000000003.jpg") for name in expanded["train_images"])
    assert result["leakage"]["overlap_sequences"] == 0
    with pytest.raises(FileExistsError):
        expand_training(config, tmp_path)


def test_expansion_rejects_changed_original_annotations(tmp_path):
    config = fixture(tmp_path)
    (tmp_path / "data/raw/official/extracted/annotations/0000000001_0000000000.csv").write_text(
        "changed"
    )
    with pytest.raises(ValueError, match="annotation changed"):
        expand_training(config, tmp_path)


def test_expansion_rejects_path_escape(tmp_path):
    config = fixture(tmp_path)
    config["dataset_dir"] = "../outside"
    with pytest.raises(ValueError, match="inside the project"):
        expand_training(config, tmp_path)
