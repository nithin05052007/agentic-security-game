"""Portable replay paths are resolved through the sequence manifest (SPEC §4)."""

import json
from pathlib import Path

import pytest

from asg.data.splits import load_split_image_paths


def test_replay_uses_manifest_and_ignores_stale_absolute_export(tmp_path: Path) -> None:
    split_dir = tmp_path / "data/splits"
    split_dir.mkdir(parents=True)
    image = tmp_path / "dataset/train/images/sequence_0001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"path resolution does not decode images")
    (split_dir / "manifest_v1.json").write_text(
        json.dumps({"test_images": [image.name]}), encoding="utf-8"
    )
    (split_dir / "test.txt").write_text("/another-machine/missing.jpg\n", encoding="utf-8")
    assert load_split_image_paths(tmp_path, "test") == [image]


def test_replay_fails_on_missing_manifest_image(tmp_path: Path) -> None:
    split_dir = tmp_path / "data/splits"
    split_dir.mkdir(parents=True)
    (split_dir / "manifest_v1.json").write_text(
        json.dumps({"test_images": ["absent.jpg"]}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="absent.jpg"):
        load_split_image_paths(tmp_path, "test")


@pytest.mark.parametrize("value", [None, "not a list", [123]])
def test_replay_rejects_invalid_manifest_split(tmp_path: Path, value) -> None:
    split_dir = tmp_path / "data/splits"
    split_dir.mkdir(parents=True)
    (split_dir / "manifest_v1.json").write_text(
        json.dumps({"test_images": value}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing or invalid"):
        load_split_image_paths(tmp_path, "test")


def test_replay_rejects_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        load_split_image_paths(tmp_path, "validation")


def test_configured_manifest_and_dataset_paths_are_respected(tmp_path: Path) -> None:
    image = tmp_path / "footage/valid/images/sequence_0001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"synthetic fixture")
    (tmp_path / "reviewed.json").write_text(
        json.dumps({"val_images": [image.name]}), encoding="utf-8"
    )
    assert load_split_image_paths(
        tmp_path, "val", manifest_path=Path("reviewed.json"), dataset_dir=Path("footage")
    ) == [image]


def test_primary_data_profile_and_embedded_dataset_paths(tmp_path):
    import yaml

    image = tmp_path / "data/processed/official/train/images/0000000371_0000_0001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"Artificial path fixture")
    manifest = tmp_path / "data/splits/official.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"test_images": [image.name], "dataset_dir": "data/processed/official"})
    )
    profile = tmp_path / "configs/data.yaml"
    profile.parent.mkdir()
    profile.write_text(
        yaml.safe_dump(
            {"manifest": "data/splits/official.json", "dataset_dir": "data/processed/official"}
        )
    )
    assert load_split_image_paths(tmp_path, "test") == [image]
    assert load_split_image_paths(tmp_path, "test", manifest_path=manifest) == [image]


@pytest.mark.parametrize("duplicate_in_manifest", [True, False])
def test_ambiguous_or_duplicate_image_names_are_rejected(tmp_path, duplicate_in_manifest) -> None:
    image = tmp_path / "dataset/train/images/sequence_0001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")
    manifest = tmp_path / "data/splits/manifest_v1.json"
    manifest.parent.mkdir(parents=True)
    names = [image.name, image.name] if duplicate_in_manifest else [image.name]
    manifest.write_text(json.dumps({"test_images": names}), encoding="utf-8")
    if not duplicate_in_manifest:
        other = tmp_path / "dataset/test/images" / image.name
        other.parent.mkdir(parents=True)
        other.write_bytes(b"ambiguous second fixture")
    with pytest.raises(ValueError, match="duplicate|Ambiguous"):
        load_split_image_paths(tmp_path, "test")
