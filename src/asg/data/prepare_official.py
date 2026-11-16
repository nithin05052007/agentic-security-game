"""Publish a measured original-annotation BIRDSAI subset (SPEC §§4, 10)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import JpegImagePlugin

from asg.data.archives import file_hash
from asg.data.birdsai import CLASS_NAMES, compute_dataset_statistics, load_dataset_records
from asg.data.leakage_check import check_split_leakage
from asg.data.official import (
    MotBox,
    exclusion_reason,
    normalized_labels,
    read_mot_annotations,
    sample_sequence_frames,
    stratify_sequences,
)
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger
from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest

logger = get_logger(__name__)


def _path(root: Path, configured: str) -> Path:
    path = (root / configured).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Official data paths must stay inside the project")
    return path


def prepare_official_dataset(config: Mapping[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Convert verified extracted original frames, preserving data and split provenance.

    Implements SPEC §§4, 10. Unknown/invalid annotations exclude the complete
    frame, not just the box. Sampling is a disclosed curated subset; it cannot
    estimate natural species/human prevalence. Existing data is never overwritten.

    Args:
        config: Resolved configs/official_dataset.yaml fields.
        root: Project/runtime directory, discovered when omitted.

    Returns:
        Completed data-run record with manifest, statistics and content hashes.
    """
    root = (root or get_repo_root()).resolve()
    cfg = dict(config)
    dataset = _path(root, cfg["dataset_dir"])
    manifest_path = _path(root, cfg["manifest"])
    raw_dir = _path(root, cfg["raw_dir"])
    output_root = _path(root, cfg["output_root"])
    if (
        not dataset.is_relative_to(root / "data/processed")
        or not manifest_path.is_relative_to(root / "data/splits")
        or not output_root.is_relative_to(root / "results")
    ):
        raise ValueError("Official output paths must use data/processed, data/splits and results")
    if dataset.exists() or manifest_path.exists():
        raise FileExistsError(
            "A processed dataset/manifest already exists; verify it or choose a new version"
        )
    if type(cfg["max_frames_per_sequence"]) is not int or cfg["max_frames_per_sequence"] <= 0:
        raise ValueError("max_frames_per_sequence must be a positive integer")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(cfg["exclude_noisy_frames"]) is not bool:
        raise ValueError("exclude_noisy_frames must be boolean")
    species = {int(key): int(value) for key, value in cfg["animal_species_to_yolo"].items()}
    if any(value not in CLASS_NAMES for value in (*species.values(), cfg["human_yolo_id"])):
        raise ValueError("Official class mapping contains an unknown model class")
    extraction = json.loads((raw_dir / "extraction_state.json").read_text(encoding="utf-8"))
    if extraction["status"] != "extracted":
        raise ValueError("A successful verified extraction is required")
    extracted = Path(extraction["destination"]).resolve()
    if not extracted.is_relative_to(raw_dir):
        raise ValueError("Recorded extraction directory escaped the approved raw-data directory")
    for name, digest in extraction["archive_sha256"].items():
        archive = (raw_dir / name).resolve()
        if not archive.is_relative_to(raw_dir) or file_hash(archive) != digest:
            raise ValueError("Official input archive changed after extraction")
    inventory = extraction["files"]
    expected_images = {relative for relative in inventory if relative.lower().endswith(".jpg")}
    observed_images = {path.relative_to(extracted).as_posix() for path in extracted.rglob("*.jpg")}
    if observed_images != expected_images:
        raise ValueError("Extracted JPEG inventory changed")
    annotations: dict[tuple[str, str], dict[int, list[MotBox]]] = {}
    annotation_hashes = {}
    for relative, digest in inventory.items():
        path = (extracted / relative).resolve()
        if not path.is_relative_to(extracted):
            raise ValueError("Extraction inventory contains an escaping path")
        matched = re.fullmatch(r"(\d{10})_(\d{10})\.csv", path.name)
        if not matched or path.parent.name.lower() != "annotations":
            continue
        if file_hash(path) != digest:
            raise ValueError("Original annotation CSV changed after extraction")
        key = (matched[1], matched[2])
        if key in annotations:
            raise ValueError("Ambiguous duplicate original annotation clip")
        annotations[key] = read_mot_annotations(
            path,
            animal_species_to_yolo=species,
            human_class=cfg["human_class"],
            animal_class=cfg["animal_class"],
            human_yolo_id=cfg["human_yolo_id"],
        )
        annotation_hashes[relative] = digest
    if not annotations:
        raise ValueError("No original MOT annotation CSVs found in the extraction")
    excluded: Counter[str] = Counter()
    candidates: dict[str, list[tuple[Path, list[MotBox]]]] = defaultdict(list)
    seen_names = set()
    for relative in sorted(expected_images):
        image = extracted / relative
        matched = re.fullmatch(r"(\d{10})_(\d{10})_(\d+)\.jpg", image.name)
        if not matched:
            raise ValueError(f"Unexpected official image naming: {image.name}")
        if image.name in seen_names:
            raise ValueError(f"Ambiguous official image: {image.name}")
        seen_names.add(image.name)
        key = (matched[1], matched[2])
        if key not in annotations:
            raise ValueError(f"No original annotations for image clip: {image.name}")
        boxes = annotations[key].get(int(matched[3]), [])
        reason = exclusion_reason(boxes, exclude_noisy=cfg["exclude_noisy_frames"])
        if reason:
            excluded[reason] += 1
        else:
            candidates[matched[1]].append((image, boxes))
    snapshot = source_manifest(root)
    snapshot_hash = source_hash(snapshot)
    logical = {
        "config": cfg,
        "source_hash": snapshot_hash,
        "archive_sha256": extraction["archive_sha256"],
        "annotation_sha256": annotation_hashes,
    }
    config_hash = hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = output_root / identity
    run.mkdir(parents=True, exist_ok=False)
    stage = dataset.with_name(dataset.name + ".preparing-" + identity)
    if not stage.resolve().is_relative_to(root / "data/processed"):
        raise ValueError("Staging directory escaped the processed-data area")
    stage.mkdir(parents=True, exist_ok=False)
    (stage / "train/images").mkdir(parents=True)
    (stage / "train/labels").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(logical), encoding="utf-8")
    save_source_snapshot(root, run, snapshot)
    (run / "git_sha.txt").write_text("UNAVAILABLE: Git deferred by the human\n", encoding="utf-8")
    versions = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    )
    (run / "env.txt").write_text(
        "\n".join([platform.python_version(), platform.platform()] + versions) + "\n",
        encoding="utf-8",
    )
    result = {
        "status": "started",
        "seed": cfg["seed"],
        "git_sha": None,
        "provenance_mode": "source_snapshot",
        "source_hash": snapshot_hash,
        "config_hash": config_hash,
        "run_dir": str(run),
    }
    (run / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    try:
        counts: dict[str, Counter[int]] = {}
        images_by_sequence: dict[str, list[str]] = {}
        files = {}
        derivations = []
        for sequence, records in sorted(candidates.items()):
            sampled = sample_sequence_frames(records, maximum=cfg["max_frames_per_sequence"])
            excluded["temporal_sampling"] += len(records) - len(sampled)
            sequence_counts: Counter[int] = Counter()
            names = []
            for image, frame_boxes in sampled:
                relative = image.relative_to(extracted).as_posix()
                if file_hash(image) != inventory[relative]:
                    raise ValueError("Selected original JPEG changed after extraction")
                try:
                    with JpegImagePlugin.JpegImageFile(image) as jpeg:
                        width, height = jpeg.size
                        jpeg.load()
                    labels = normalized_labels(frame_boxes, width, height)
                except (OSError, SyntaxError, ValueError):
                    excluded["invalid_selected_image_or_visible_bbox"] += 1
                    continue
                copied = stage / "train/images" / image.name
                label = stage / "train/labels" / f"{image.stem}.txt"
                shutil.copyfile(image, copied)
                label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
                if file_hash(copied) != inventory[relative]:
                    raise ValueError("JPEG changed while copying")
                for path in (copied, label):
                    files[path.relative_to(stage).as_posix()] = file_hash(path)
                sequence_counts.update(
                    box.class_id for box in frame_boxes if box.class_id is not None
                )
                names.append(image.name)
                derivations.append(
                    {
                        "image_name": image.name,
                        "source_image": relative,
                        "source_sha256": inventory[relative],
                        "width": width,
                        "height": height,
                        "original_partition": "TestReal"
                        if "conservation_drones_test_real" in image.parts
                        else "TrainReal",
                    }
                )
            if names:
                counts[sequence], images_by_sequence[sequence] = sequence_counts, names
        for cls in cfg["required_independent_classes"]:
            if sum(class_counts.get(cls, 0) > 0 for class_counts in counts.values()) < 3:
                raise ValueError(
                    f"Not enough independent sampled sequences for required class {cls}"
                )
        assignments = stratify_sequences(
            counts,
            {seq: len(names) for seq, names in images_by_sequence.items()},
            ratios=cfg["ratios"],
            rng=np.random.default_rng(cfg["seed"]),
            trials=cfg["split_trials"],
            minimum_sequences=cfg.get("minimum_sequences_by_class"),
        )
        if any(
            sum(
                class_counts.get(cls, 0)
                for seq, class_counts in counts.items()
                if assignments[seq] == "train"
            )
            == 0
            for cls in cfg["required_training_classes"]
        ):
            raise ValueError("A required detector class has no training support")
        split_map = {
            name: assignments[sequence]
            for sequence, names in images_by_sequence.items()
            for name in names
        }
        manifest = {
            "version": "2.0",
            "dataset_name": "BIRDSAI_official_curated_real_v1",
            "assignment_unit": "sequence_id",
            "dataset_dir": cfg["dataset_dir"],
            "sequence_splits": assignments,
            "sequence_class_counts": {
                seq: {CLASS_NAMES[cls]: count for cls, count in class_counts.items()}
                for seq, class_counts in counts.items()
            },
            "split_map": dict(sorted(split_map.items())),
            "total_images": len(split_map),
            "curation_config_hash": config_hash,
            "source_type": "real",
            "split_protocol": "Custom whole-video split; does not preserve original TrainReal/TestReal membership",
        }
        for split in ("train", "val", "test"):
            manifest[f"{split}_images"] = sorted(
                name for name, assigned in split_map.items() if assigned == split
            )
        manifest["split_counts"] = {
            split: len(manifest[f"{split}_images"]) for split in ("train", "val", "test")
        }
        temporary_manifest = run / "manifest.json"
        temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        check_split_leakage(temporary_manifest)
        images, annotations_frame = load_dataset_records(stage)
        stats = compute_dataset_statistics(images, annotations_frame)
        annotations_frame["logical_split"] = annotations_frame["image_name"].map(split_map)
        stats["split_class_counts"] = {
            split: {name: int(count) for name, count in group["class_name"].value_counts().items()}
            for split, group in annotations_frame.groupby("logical_split")
        }
        stats["split_counts"] = manifest["split_counts"]
        for relative, digest in files.items():
            if file_hash(stage / relative) != digest:
                raise ValueError("Processed data changed before publication")
        if source_hash(source_manifest(root)) != snapshot_hash:
            raise ValueError("Source/configuration changed during dataset preparation")
        # Both checked paths are inside this new processed-data area. Preserve all
        # older datasets and failed staging directories; no recursive deletion.
        if not dataset.resolve().is_relative_to(root / "data/processed") or dataset.exists():
            raise ValueError("Final dataset path changed or appeared while preparing")
        stage.rename(dataset)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2) + "\n")
        (run / "processed_fingerprints.json").write_text(
            json.dumps(files, indent=2), encoding="utf-8"
        )
        (run / "derivations.json").write_text(json.dumps(derivations, indent=2), encoding="utf-8")
        result.update(
            status="completed",
            dataset_dir=cfg["dataset_dir"],
            manifest=cfg["manifest"],
            manifest_sha256=file_hash(manifest_path),
            statistics=stats,
            exclusions=dict(excluded),
            scope="Curated known-class real subset; temporal cap and class-support reservation alter prevalence",
            limitations=[
                "Custom split differs from official TrainReal/TestReal benchmark",
                "Unknown-species/noise-flag exclusions change the evaluated population",
                "No synthetic-source or per-frame day/night comparison",
            ],
        )
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        (run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("Prepared original BIRDSAI subset: %s", run)
    return result
