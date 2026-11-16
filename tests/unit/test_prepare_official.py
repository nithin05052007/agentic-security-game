"""Original-format conversion with tiny artificial archives, not research data."""

import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image

from asg.data.archives import extract_official_archives, file_hash
from asg.data.prepare_official import prepare_official_dataset
from asg.data.splits import load_split_image_paths
from asg.utils.provenance import verify_source_snapshot


def test_original_fixture_conversion_has_independent_human_support(tmp_path, monkeypatch):
    from asg.data import sources

    monkeypatch.setattr(sources, "get_repo_root", lambda: tmp_path)
    raw = tmp_path / "data/raw/fixture"
    raw.mkdir(parents=True)
    source = tmp_path / "src/asg/fixture.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Artificial unit-test source, not a research run\n")
    metadata = tmp_path / "data/metadata/birdsai_sequence_sources.json"
    metadata.parent.mkdir()
    metadata.write_text(
        json.dumps({"sequence_sources": {f"{index:010d}": "real" for index in range(6)}})
    )
    pixels = io.BytesIO()
    Image.new("RGB", (64, 64)).save(pixels, format="JPEG")
    archives = {}
    for split, indices in (("train", range(3)), ("test", range(3, 6))):
        name = f"conservation_drones_{split}_real.zip"
        archive = raw / name
        with zipfile.ZipFile(archive, "w") as zipped:
            for index in indices:
                clip = f"{index:010d}_0000000000"
                rows = []
                for frame in range(2):
                    zipped.writestr(f"images/{clip}/{clip}_{frame:010d}.jpg", pixels.getvalue())
                    rows.extend(
                        f"{frame},{cls},0,0,10,10,{cls},{species},0,0"
                        for cls, species in ((1, -1), (0, 1), (0, 2))
                    )
                if index == 0:
                    rows.extend(
                        ["0,4,0,0,10,10,0,3,0,0", "0,5,0,0,10,10,0,4,0,0", "2,6,0,0,10,10,0,-1,0,0"]
                    )
                    zipped.writestr(f"images/{clip}/{clip}_0000000002.jpg", pixels.getvalue())
                zipped.writestr(f"annotations/{clip}.csv", "\n".join(rows) + "\n")
        archives[name] = {"status": "completed", "sha256": file_hash(archive)}
    (raw / "download_state.json").write_text(
        json.dumps({"status": "downloaded", "archives": archives})
    )
    extract_official_archives(raw, max_bytes=100_000)
    cfg = {
        "raw_dir": "data/raw/fixture",
        "dataset_dir": "data/processed/fixture",
        "manifest": "data/splits/official_fixture.json",
        "output_root": "results/fixture",
        "seed": 17,
        "max_frames_per_sequence": 2,
        "split_trials": 100,
        "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
        "exclude_noisy_frames": True,
        "human_class": 1,
        "animal_class": 0,
        "human_yolo_id": 3,
        "animal_species_to_yolo": {1: 1, 2: 4, 3: 2, 4: 0},
        "required_independent_classes": [1, 3, 4],
        "required_training_classes": [0, 1, 2, 3, 4],
    }
    result = prepare_official_dataset(cfg, tmp_path)
    assert result["status"] == "completed"
    assert result["git_sha"] is None
    assert result["exclusions"]["unmapped_annotation_in_frame"] == 1
    verify_source_snapshot(Path(result["run_dir"]), result["source_hash"])
    for split in ("train", "val", "test"):
        assert result["statistics"]["split_class_counts"][split]["human"] > 0
        paths = load_split_image_paths(tmp_path, split, manifest_path=tmp_path / cfg["manifest"])
        assert paths
        assert all(path.read_bytes() == pixels.getvalue() for path in paths)
    assert not (
        tmp_path / cfg["dataset_dir"] / "train/images/0000000000_0000000000_0000000002.jpg"
    ).exists()
    with pytest.raises(FileExistsError):
        prepare_official_dataset(cfg, tmp_path)
    # Recover conversion completion followed by interrupted profile publication.
    configuration = tmp_path / "configs"
    configuration.mkdir()
    (configuration / "official_real_data.yaml").write_text(
        yaml.safe_dump({"max_extracted_bytes": 100_000})
    )
    (configuration / "official_dataset.yaml").write_text(yaml.safe_dump(cfg))
    (raw / "conversion_state.json").write_text(json.dumps(result))
    script = Path(__file__).resolve().parents[2] / "scripts/prepare_official_data.py"
    spec = importlib.util.spec_from_file_location("prepare_official_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.prepare(extract=False, root=tmp_path)["status"] == "completed"
    profile = yaml.safe_load((configuration / "data.yaml").read_text())
    assert profile["manifest"] == cfg["manifest"]
    assert load_split_image_paths(tmp_path, "test")
