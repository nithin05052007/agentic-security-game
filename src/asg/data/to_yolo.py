"""Export sequence-level splits to Ultralytics YOLO dataset configuration.

Generates split text manifests (train.txt, val.txt, test.txt) containing image paths
and writes a Hydra/YOLO data configuration file pointing to the zero-leakage splits.
"""

from pathlib import Path
from typing import Any

import yaml

from asg.data.birdsai import CLASS_NAMES
from asg.data.splits import load_split_image_paths
from asg.utils.config import get_repo_root


def export_yolo_splits(
    manifest_path: Path,
    output_dir: Path,
    *,
    dataset_dir: Path | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Export sequence splits into YOLO text manifests and data.yaml.

    Args:
        manifest_path: Path to JSON manifest (manifest_v1.json).
        output_dir: Directory where train.txt, val.txt, test.txt, and yaml config will be written.
        dataset_dir: Optional physical dataset override; otherwise use manifest metadata.
        root: Optional project/runtime root, discovered when omitted.

    Returns:
        dict with paths and counts.
    """
    root = (root or get_repo_root()).resolve()
    output_dir = (root / output_dir).resolve()
    if not output_dir.is_relative_to(root):
        raise ValueError("YOLO exports must stay inside the project")
    output_dir.mkdir(parents=True, exist_ok=True)

    result_counts = {}
    for split_key in ["train", "val", "test"]:
        txt_path = output_dir / f"{split_key}.txt"

        lines = [
            str(path.resolve())
            for path in load_split_image_paths(
                root, split_key, manifest_path=manifest_path, dataset_dir=dataset_dir
            )
        ]

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        result_counts[split_key] = len(lines)

    # Write YOLO data.yaml
    yolo_yaml_path = output_dir / "birdsai_sequence.yaml"
    yolo_data = {
        "path": str(output_dir.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }

    with open(yolo_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yolo_data, f, sort_keys=False)

    return {
        "yaml_path": str(yolo_yaml_path.resolve()),
        "train_txt": str((output_dir / "train.txt").resolve()),
        "val_txt": str((output_dir / "val.txt").resolve()),
        "test_txt": str((output_dir / "test.txt").resolve()),
        "counts": result_counts,
    }


def main() -> None:
    root = get_repo_root()
    profile = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    manifest_file = root / profile["manifest"]
    out_dir = root / "data" / "splits"
    res = export_yolo_splits(manifest_file, out_dir, dataset_dir=root / profile["dataset_dir"])
    print("Exported YOLO sequence split configuration:")
    print(f"  YAML:  {res['yaml_path']}")
    print(f"  Train: {res['counts']['train']} images")
    print(f"  Val:   {res['counts']['val']} images")
    print(f"  Test:  {res['counts']['test']} images")


if __name__ == "__main__":
    main()
