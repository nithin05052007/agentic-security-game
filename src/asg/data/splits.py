"""Deterministic whole-sequence dataset splitting (SPEC.md §4)."""

import json
from pathlib import Path
from typing import Any

import yaml

from asg.data.birdsai import load_dataset_records

# Fixed, reviewed assignments keep the released manifest reproducible. Sparse
# classes occur in only one sequence, so class presence cannot be balanced across
# all three splits without violating the whole-sequence requirement.
SEQUENCE_SPLITS = {
    "0000000010": "train",
    "0000000011": "train",
    "0000000012": "val",
    "0000000054": "train",
    "0000000055": "test",
    "0000000056": "train",
    "0000000058": "val",
    "0000000060": "test",
    "0000000062": "test",
    "0000000065": "test",
    "0000000067": "train",
    "0000000349": "train",
    "0000000351": "train",
    "0000000352": "train",
    "0000000353": "val",
    "0000000358": "train",
    "0000000359": "train",
    "0000000367": "val",
    "0000000371": "train",
}


def load_split_image_paths(
    root: Path,
    split: str,
    *,
    manifest_path: Path | None = None,
    dataset_dir: Path | None = None,
) -> list[Path]:
    """Resolve split images from the sequence manifest, independently of text exports.

    Implements SPEC §4 and supports qualitative replay in SPEC §8. Local image
    paths are rebuilt from file names so exports from another machine are ignored.

    Args:
        root: Repository root containing data/splits and dataset directories.
        split: Named split, one of train, val, or test.
        manifest_path: Optional configured manifest; relative paths use root.
        dataset_dir: Optional configured dataset directory; relative paths use root.

    Returns:
        Image paths in manifest order.

    Raises:
        ValueError: If a split is invalid, contains duplicates, or image names are ambiguous.
        FileNotFoundError: If the manifest or a listed image is missing.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split!r}")
    root = root.resolve()
    using_default_manifest = manifest_path is None
    profile_path = root / "configs/data.yaml"
    profile = (
        yaml.safe_load(profile_path.read_text(encoding="utf-8")) if profile_path.is_file() else {}
    )
    if not isinstance(profile, dict):
        raise ValueError("The primary data profile must be a mapping")
    if manifest_path is None:
        if profile.get("manifest"):
            manifest_path = root / profile["manifest"]
        else:
            current = root / "data/splits/manifest_v2.json"
            manifest_path = current if current.is_file() else root / "data/splits/manifest_v1.json"
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    if not manifest_path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Manifest path must stay inside the project")
    with manifest_path.open(encoding="utf-8") as f:
        manifest = json.load(f)
    dataset_dir = dataset_dir or root / manifest.get(
        "dataset_dir",
        profile.get("dataset_dir", "dataset") if using_default_manifest else "dataset",
    )
    if not dataset_dir.is_absolute():
        dataset_dir = root / dataset_dir
    if not dataset_dir.resolve().is_relative_to(root.resolve()):
        raise ValueError("Dataset path must stay inside the project")
    image_names = manifest.get(f"{split}_images")
    if not isinstance(image_names, list) or not all(isinstance(name, str) for name in image_names):
        raise ValueError(f"Split {split!r} is missing or invalid in {manifest_path}")
    if len(image_names) != len(set(image_names)):
        raise ValueError(f"Split {split!r} contains duplicate image names")
    image_index: dict[str, Path] = {}
    for source_split in ("train", "valid", "test"):
        for image_path in (dataset_dir / source_split / "images").glob("*.jpg"):
            if image_path.name in image_index:
                raise ValueError(f"Ambiguous image name in dataset: {image_path.name}")
            image_index[image_path.name] = image_path
    missing = set(image_names) - image_index.keys()
    if missing:
        raise FileNotFoundError(f"Manifest images missing from dataset: {sorted(missing)[:5]}")
    return [image_index[name] for name in image_names]


def create_sequence_splits(dataset_dir: Path, output_manifest_path: Path) -> dict[str, Any]:
    """Assign each complete video sequence to one split, as required by SPEC §4.

    Raises:
        ValueError: If the dataset contains a sequence without a reviewed assignment.
    """
    images_df, annotations_df = load_dataset_records(dataset_dir)
    found_sequences = set(images_df["sequence_id"].astype(str))
    unknown = found_sequences - SEQUENCE_SPLITS.keys()
    missing = SEQUENCE_SPLITS.keys() - found_sequences
    if unknown:
        raise ValueError(f"Sequences have no reviewed split assignment: {sorted(unknown)}")
    if missing:
        raise ValueError(f"Reviewed sequences are absent from dataset: {sorted(missing)}")

    split_map = {
        str(row.image_name): SEQUENCE_SPLITS[str(row.sequence_id)]
        for row in images_df.itertuples(index=False)
    }
    split_images = {
        split: sorted(image for image, assigned in split_map.items() if assigned == split)
        for split in ("train", "val", "test")
    }
    manifest = {
        "version": "2.0",
        "dataset_name": "BIRDSAI_sequence_splits",
        "assignment_unit": "sequence_id",
        "sequence_splits": dict(sorted(SEQUENCE_SPLITS.items())),
        "total_images": len(split_map),
        "split_counts": {split: len(images) for split, images in split_images.items()},
        "train_images": split_images["train"],
        "val_images": split_images["val"],
        "test_images": split_images["test"],
        "split_map": dict(sorted(split_map.items())),
        "sequence_class_counts": {
            str(sequence): {
                str(name): int(count) for name, count in group["class_name"].value_counts().items()
            }
            for sequence, group in annotations_df.groupby("sequence_id")
        },
    }

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    from asg.utils.config import get_repo_root

    root = get_repo_root()
    manifest_file = root / "data" / "splits" / "manifest_v2.json"
    manifest = create_sequence_splits(root / "dataset", manifest_file)
    print(f"Created split manifest at {manifest_file}:")
    for split, count in manifest["split_counts"].items():
        print(f"  {split}: {count} images")
