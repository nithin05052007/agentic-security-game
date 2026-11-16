"""Expand training frames from verified local BIRDSAI sources (SPEC §4).

The existing validation/test lists and labels remain byte-identical. Additional
frames come exclusively from already assigned training videos. Sampling more
frames does not establish generalization to new videos.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from asg.data.leakage_check import check_split_leakage
from asg.data.official import (
    exclusion_reason,
    normalized_labels,
    read_mot_annotations,
    sample_sequence_frames,
)
from asg.data.splits import load_split_image_paths
from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Expansion paths must remain inside the project")
    return path


def expand_training(config: dict[str, Any], root: Path) -> dict[str, Any]:
    """Publish a new dataset without changing original held-out inputs.

    Args:
        config: Existing manifest/raw directory, new output paths and sample cap.
        root: Project root containing verified extracted archives.

    Returns:
        Measured expansion record with exact input and output hashes.

    Raises:
        ValueError: Inputs fail verification or source/frame boundaries conflict.
        FileExistsError: A requested output already exists.
    """
    root = root.resolve()
    base_path = _inside(root, config["base_manifest"])
    target = _inside(root, config["dataset_dir"])
    manifest_path = _inside(root, config["manifest"])
    raw = _inside(root, config["raw_dir"])
    output = _inside(root, config["output_root"])
    cap = config["max_additional_per_sequence"]
    if type(cap) is not int or not 1 <= cap <= 2000:
        raise ValueError("Additional-frame cap must be between 1 and 2000")
    if not target.is_relative_to(root / "data/processed") or not manifest_path.is_relative_to(
        root / "data/splits"
    ):
        raise ValueError("Expanded outputs must use data/processed and data/splits")
    if not output.is_relative_to(root / "results"):
        raise ValueError("Expansion logs must use results")
    if target.exists() or manifest_path.exists():
        raise FileExistsError("Expanded dataset and manifest must be new paths")
    check_split_leakage(base_path)
    base = json.loads(base_path.read_text(encoding="utf-8"))
    base_dataset = _inside(root, base["dataset_dir"])
    splits = {
        split: load_split_image_paths(
            root, split, manifest_path=base_path, dataset_dir=base_dataset
        )
        for split in ("train", "val", "test")
    }
    train_sequences = {path.name.split("_")[0] for path in splits["train"]}
    held_sequences = {
        path.name.split("_")[0] for split in ("val", "test") for path in splits[split]
    }
    if train_sequences & held_sequences:
        raise ValueError("Training and held-out videos overlap")
    extraction = json.loads((raw / "extraction_state.json").read_text(encoding="utf-8"))
    if extraction["status"] != "extracted":
        raise ValueError("A verified extracted source is required")
    extracted = Path(extraction["destination"]).resolve()
    if not extracted.is_relative_to(raw):
        raise ValueError("Extraction path escaped the approved raw directory")
    inventory = extraction["files"]
    annotations = {}
    for relative, expected in inventory.items():
        path = (extracted / relative).resolve()
        if not path.is_relative_to(extracted):
            raise ValueError("Inventory path escaped extraction")
        match = re.fullmatch(r"(\d{10})_(\d{10})\.csv", path.name)
        if (
            not match
            or path.parent.name.lower() != "annotations"
            or match[1] not in train_sequences
        ):
            continue
        if _hash(path) != expected:
            raise ValueError("Original training annotation changed")
        key = (match[1], match[2])
        if key in annotations:
            raise ValueError("Ambiguous source annotation clip")
        annotations[key] = read_mot_annotations(
            path,
            animal_species_to_yolo={
                int(k): int(v) for k, v in config["animal_species_to_yolo"].items()
            },
            human_class=1,
            animal_class=0,
            human_yolo_id=3,
        )
    candidates = defaultdict(list)
    old_names = {path.name for paths in splits.values() for path in paths}
    for relative in inventory:
        path = extracted / relative
        match = re.fullmatch(r"(\d{10})_(\d{10})_(\d+)\.jpg", path.name)
        if not match or match[1] not in train_sequences or path.name in old_names:
            continue
        raw_boxes = annotations.get((match[1], match[2]), {}).get(int(match[3]), [])
        # Existing backgrounds remain; add only positively annotated clean frames.
        if raw_boxes and exclusion_reason(raw_boxes, exclude_noisy=True) is None:
            candidates[match[1]].append((path, raw_boxes))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = output / stamp
    run.mkdir(parents=True, exist_ok=False)
    stage = target.with_name(target.name + ".preparing-" + stamp)
    (stage / "train/images").mkdir(parents=True)
    (stage / "train/labels").mkdir(parents=True)
    snapshot = source_manifest(root)
    save_source_snapshot(root, run, snapshot)
    (run / "config.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run / "env.txt").write_text(f"Python {platform.python_version()}\n", encoding="utf-8")
    (run / "git_sha.txt").write_text("unavailable: human deferred Git\n", encoding="utf-8")
    result: dict[str, Any] = {
        "status": "preparing",
        "seed": 17,
        "source_hash": source_hash(snapshot),
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "base_manifest_sha256": _hash(base_path),
        "git_sha": None,
        "run_dir": str(run),
    }

    def record() -> None:
        (run / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    record()
    files = {}
    held_hashes = set()
    counts: Counter[int] = Counter()
    added_names = []
    derivations = []
    try:
        for split, paths in splits.items():
            for path in paths:
                label = path.parent.parent / "labels" / f"{path.stem}.txt"
                for source, folder in ((path, "images"), (label, "labels")):
                    destination = stage / "train" / folder / source.name
                    shutil.copyfile(source, destination)
                    expected = _hash(source)
                    if _hash(destination) != expected:
                        raise ValueError("Base file changed while copying")
                    files[destination.relative_to(stage).as_posix()] = expected
                if split in ("val", "test"):
                    held_hashes.add(_hash(path))
        excluded: Counter[str] = Counter()
        for _sequence, values in sorted(candidates.items()):
            for image, boxes in sample_sequence_frames(values, maximum=cap):
                relative = image.relative_to(extracted).as_posix()
                if _hash(image) != inventory[relative]:
                    raise ValueError("Selected original image changed")
                if inventory[relative] in held_hashes:
                    excluded["exact_image_duplicate_of_heldout"] += 1
                    continue
                with Image.open(image) as decoded:
                    width, height = decoded.size
                    decoded.load()
                try:
                    lines = normalized_labels(boxes, width, height)
                except ValueError:
                    excluded["invalid_visible_box"] += 1
                    continue
                destination = stage / "train/images" / image.name
                if destination.exists():
                    raise ValueError("Ambiguous duplicate added frame")
                shutil.copyfile(image, destination)
                label = stage / "train/labels" / f"{image.stem}.txt"
                label.write_text("\n".join(lines) + "\n", encoding="utf-8")
                for path in (destination, label):
                    files[path.relative_to(stage).as_posix()] = _hash(path)
                added_names.append(image.name)
                counts.update(box.class_id for box in boxes if box.class_id is not None)
                derivations.append(
                    {"image": image.name, "source": relative, "source_sha256": inventory[relative]}
                )
        manifest = dict(base)
        manifest.update(
            dataset_name="BIRDSAI_training_expansion_v1",
            dataset_dir=config["dataset_dir"],
            base_manifest_sha256=_hash(base_path),
            expansion_config_hash=result["config_hash"],
            expansion_run=run.relative_to(root).as_posix(),
        )
        manifest["train_images"] = sorted(base["train_images"] + added_names)
        manifest["split_map"] = {
            name: split for split in splits for name in manifest[f"{split}_images"]
        }
        manifest["split_counts"] = {split: len(manifest[f"{split}_images"]) for split in splits}
        manifest["total_images"] = sum(manifest["split_counts"].values())
        # Historical class-count summaries describe the old sample, not the expansion.
        manifest.pop("sequence_class_counts", None)
        temporary = run / "manifest.json"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        leakage = check_split_leakage(temporary)
        for split in ("val", "test"):
            if manifest[f"{split}_images"] != base[f"{split}_images"]:
                raise ValueError("Held-out frame list changed")
        for relative, expected in files.items():
            if _hash(stage / relative) != expected:
                raise ValueError("Expanded output changed before publication")
        if source_hash(source_manifest(root)) != result["source_hash"]:
            raise ValueError("Source/configuration changed during preparation")
        stage.rename(target)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(temporary, manifest_path)
        (run / "files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
        (run / "derivations.json").write_text(json.dumps(derivations, indent=2), encoding="utf-8")
        result.update(
            status="completed",
            added_training_images=len(added_names),
            added_class_objects=dict(counts),
            split_counts=manifest["split_counts"],
            excluded=dict(excluded),
            leakage=leakage,
            manifest=config["manifest"],
            dataset_dir=config["dataset_dir"],
            heldout_files_byte_identical=True,
        )
        record()
        return result
    except Exception as exc:
        result.update(status="failed", error=repr(exc))
        record()
        raise
