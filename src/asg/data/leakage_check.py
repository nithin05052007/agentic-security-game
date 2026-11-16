"""Leakage check utility asserting zero sequence/frame overlap across splits.

Reference:
    SPEC.md §4: "leakage_check.py must assert zero sequence overlap and be a CI test on the split manifest."
"""

import json
import sys
from pathlib import Path
from typing import Any

import yaml


def _require(condition: bool, message: str) -> None:
    """Keep required validation active even when Python runs with -O."""
    if not condition:
        raise AssertionError(message)


def check_split_leakage(manifest_path: Path) -> dict[str, Any]:
    """Verify that train, val, and test splits have zero frame or sequence leakage.

    Args:
        manifest_path: Path to the split manifest JSON.

    Returns:
        dict with leakage check details and status.

    Raises:
        AssertionError: If any leakage or sequence overlap is detected.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    train_imgs = set(manifest.get("train_images", []))
    val_imgs = set(manifest.get("val_images", []))
    test_imgs = set(manifest.get("test_images", []))

    # 1. Exact image filename overlap check
    train_val_overlap = train_imgs & val_imgs
    train_test_overlap = train_imgs & test_imgs
    val_test_overlap = val_imgs & test_imgs

    _require(not train_val_overlap, f"Leakage: {len(train_val_overlap)} images in train and val")
    _require(not train_test_overlap, f"Leakage: {len(train_test_overlap)} images in train and test")
    _require(not val_test_overlap, f"Leakage: {len(val_test_overlap)} images in val and test")

    # 2. Extract sequences, sub-sequences, and base frames
    def parse_img(img_name: str) -> tuple[str, str, str]:
        parts = img_name.split("_")
        seq = parts[0]
        subseq = f"{parts[0]}_{parts[1]}" if len(parts) > 1 else parts[0]
        frame = parts[2] if len(parts) > 2 else ""
        return seq, subseq, f"{subseq}_{frame}"

    train_base_frames = {parse_img(img)[2] for img in train_imgs}
    val_base_frames = {parse_img(img)[2] for img in val_imgs}
    test_base_frames = {parse_img(img)[2] for img in test_imgs}

    # Verify zero base-frame overlap (ensures augmented variants cannot leak across splits)
    frame_tv = train_base_frames & val_base_frames
    frame_tt = train_base_frames & test_base_frames
    frame_vt = val_base_frames & test_base_frames

    _require(not frame_tv, f"Base frame leakage between train and val: {frame_tv}")
    _require(not frame_tt, f"Base frame leakage between train and test: {frame_tt}")
    _require(not frame_vt, f"Base frame leakage between val and test: {frame_vt}")

    # 3. Every video sequence, including multi-subclip sequences, is atomic.
    train_sequences = {parse_img(img)[0] for img in train_imgs}
    val_sequences = {parse_img(img)[0] for img in val_imgs}
    test_sequences = {parse_img(img)[0] for img in test_imgs}
    seq_tv = train_sequences & val_sequences
    seq_tt = train_sequences & test_sequences
    seq_vt = val_sequences & test_sequences
    _require(not seq_tv, f"Whole-sequence leakage between train and val: {seq_tv}")
    _require(not seq_tt, f"Whole-sequence leakage between train and test: {seq_tt}")
    _require(not seq_vt, f"Whole-sequence leakage between val and test: {seq_vt}")

    split_map = manifest.get("split_map")
    if split_map is not None:
        listed_images = train_imgs | val_imgs | test_imgs
        _require(set(split_map) == listed_images, "split_map does not match split image lists")
        expected = {
            image: split
            for split, images in (("train", train_imgs), ("val", val_imgs), ("test", test_imgs))
            for image in images
        }
        _require(split_map == expected, "split_map assignments disagree with split image lists")

    return {
        "status": "PASSED",
        "train_count": len(train_imgs),
        "val_count": len(val_imgs),
        "test_count": len(test_imgs),
        "overlap_images": 0,
        "overlap_base_frames": 0,
        "overlap_sequences": 0,
    }


def main() -> None:
    from asg.utils.config import get_repo_root

    root = get_repo_root()
    profile = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    manifest_file = (root / profile["manifest"]).resolve()
    if not manifest_file.is_relative_to(root.resolve()):
        raise ValueError("Primary manifest must stay inside the project")
    try:
        res = check_split_leakage(manifest_file)
        print("=" * 60)
        print("LEAKAGE CHECK PASSED: ZERO SEQUENCE & FRAME OVERLAP")
        print(f"  Train: {res['train_count']} images")
        print(f"  Val:   {res['val_count']} images")
        print(f"  Test:  {res['test_count']} images")
        print("=" * 60)
        sys.exit(0)
    except Exception as e:
        print("=" * 60)
        print(f"LEAKAGE CHECK FAILED: {e}")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
