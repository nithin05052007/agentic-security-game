"""Original BIRDSAI MOT conversion and whole-sequence curation (SPEC §4)."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotBox:
    """One original MOT annotation; class_id=None preserves an unmapped category."""

    class_id: int | None
    xywh: tuple[float, float, float, float]
    noisy: bool


def read_mot_annotations(
    path: Path,
    *,
    animal_species_to_yolo: Mapping[int, int],
    human_class: int,
    animal_class: int,
    human_yolo_id: int,
) -> dict[int, list[MotBox]]:
    """Read the documented MOT columns without inventing species labels (SPEC §4).

    Args:
        path: Original annotation CSV.
        animal_species_to_yolo: Reviewed official species-to-model class mapping.
        human_class: Original coarse human class ID.
        animal_class: Original coarse animal class ID.
        human_yolo_id: Model human class ID; coarse human labels are authoritative.

    Returns:
        Frame indices mapped to all annotations, including unmapped/noisy boxes.
    """
    frames: dict[int, list[MotBox]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream), start=1):
            if not row:
                continue
            if len(row) != 10:
                raise ValueError(f"Expected ten MOT columns at {path}:{line}")
            values = [float(value) for value in row]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Nonfinite MOT value at {path}:{line}")
            if any(not values[index].is_integer() for index in (0, 1, 6, 7, 8, 9)) or values[0] < 0:
                raise ValueError(f"Invalid integer MOT field at {path}:{line}")
            frame, cls, species, noisy = (int(values[index]) for index in (0, 6, 7, 9))
            if noisy not in {0, 1} or int(values[8]) not in {0, 1}:
                raise ValueError(f"Invalid MOT noise/occlusion flag at {path}:{line}")
            mapped: int | None
            if cls == human_class:
                mapped = human_yolo_id
            elif cls == animal_class:
                mapped = animal_species_to_yolo.get(species)
            else:
                mapped = None
            frames[frame].append(
                MotBox(mapped, (values[2], values[3], values[4], values[5]), bool(noisy))
            )
    return dict(frames)


def exclusion_reason(boxes: Sequence[MotBox], *, exclude_noisy: bool) -> str | None:
    """Keep unmapped/invalid annotations from becoming false background (SPEC §4)."""
    if any(box.class_id is None for box in boxes):
        return "unmapped_annotation_in_frame"
    if any(box.xywh[2] <= 0 or box.xywh[3] <= 0 for box in boxes):
        return "nonpositive_annotation_area"
    if exclude_noisy and any(box.noisy for box in boxes):
        return "dataset_noise_flag"
    return None


def normalized_labels(boxes: Sequence[MotBox], width: int, height: int) -> list[str]:
    """Clip original-pixel boxes to the measured image and convert to YOLO (SPEC §4).

    Args:
        boxes: Known-class annotations for one selected frame.
        width: Measured image width in pixels.
        height: Measured image height in pixels.

    Returns:
        Normalized class/cx/cy/w/h lines; a true background has no lines.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    lines = []
    for box in boxes:
        if box.class_id is None:
            raise ValueError("Unmapped annotation cannot be dropped from a negative frame")
        x, y, w, h = box.xywh
        if not all(math.isfinite(value) for value in box.xywh) or w <= 0 or h <= 0:
            raise ValueError("Invalid annotation geometry")
        left, top, right, bottom = (
            max(0.0, x),
            max(0.0, y),
            min(float(width), x + w),
            min(float(height), y + h),
        )
        if right <= left or bottom <= top:
            raise ValueError("Annotation has no visible image intersection")
        values = (
            (left + right) / (2 * width),
            (top + bottom) / (2 * height),
            (right - left) / width,
            (bottom - top) / height,
        )
        lines.append(f"{box.class_id} " + " ".join(f"{value:.8f}" for value in values))
    return lines


def sample_sequence_frames(
    records: Sequence[tuple[Path, Sequence[MotBox]]],
    *,
    maximum: int,
) -> list[tuple[Path, Sequence[MotBox]]]:
    """Sample uniformly in lexical time order, retaining observed class support.

    Implements SPEC §4 as a documented curated subset, not natural prevalence.
    A median frame for each represented class is reserved before uniform sampling.

    Args:
        records: Eligible image/annotation pairs from a complete video sequence.
        maximum: Explicit maximum frames retained for that video.

    Returns:
        Deterministic selected frames in time order.
    """
    if maximum <= 0:
        raise ValueError("Frame limit must be positive")
    ordered = sorted(records, key=lambda record: record[0].name)
    if len(ordered) <= maximum:
        return ordered
    per_class: dict[int, list[int]] = defaultdict(list)
    for index, (_, boxes) in enumerate(ordered):
        for class_id in {box.class_id for box in boxes if box.class_id is not None}:
            per_class[class_id].append(index)
    reserved = {indices[len(indices) // 2] for indices in per_class.values()}
    if len(reserved) > maximum:
        raise ValueError("Frame limit cannot preserve observed class support")
    remaining = [index for index in range(len(ordered)) if index not in reserved]
    positions = np.linspace(0, len(remaining) - 1, maximum - len(reserved), dtype=int)
    selected = reserved | {remaining[index] for index in positions}
    return [ordered[index] for index in sorted(selected)]


def stratify_sequences(
    sequence_counts: Mapping[str, Mapping[int, int]],
    sequence_images: Mapping[str, int],
    *,
    ratios: Mapping[str, float],
    rng: np.random.Generator,
    trials: int,
    minimum_sequences: Mapping[int, Mapping[str, int]] | None = None,
) -> dict[str, str]:
    """Search whole-sequence assignments with explicit class-support constraints.

    Implements SPEC §4. Classes in at least three videos must occur in all splits;
    two-video classes need train/val; single-video classes stay in train. The
    objective balances image and splittable-class annotation fractions. This is
    deterministic given the generator state and does not claim a global optimum.

    Args:
        sequence_counts: Per-video model-class annotation counts after curation.
        sequence_images: Per-video retained frame counts.
        ratios: Positive train/val/test target fractions summing to one.
        rng: Explicit generator for candidate assignments.
        trials: Maximum randomized candidate assignments to evaluate.
        minimum_sequences: Optional stricter per-class video-count minima by split.

    Returns:
        Video IDs mapped to train/val/test; infeasible coverage raises.
    """
    splits = ("train", "val", "test")
    if (
        set(ratios) != set(splits)
        or any(ratios[s] <= 0 for s in splits)
        or not math.isclose(sum(ratios.values()), 1)
    ):
        raise ValueError("Require positive train/val/test fractions summing to one")
    if set(sequence_counts) != set(sequence_images) or trials <= 0:
        raise ValueError("Sequence/image keys must agree and trials must be positive")
    if any(count <= 0 for count in sequence_images.values()):
        raise ValueError("Every sequence must have retained images")
    classes = sorted(
        {cls for counts in sequence_counts.values() for cls, count in counts.items() if count > 0}
    )
    support = {
        cls: {seq for seq, counts in sequence_counts.items() if counts.get(cls, 0) > 0}
        for cls in classes
    }
    minima = minimum_sequences or {}
    for cls, requested in minima.items():
        if set(requested) - set(splits) or any(
            type(value) is not int or value < 0 for value in requested.values()
        ):
            raise ValueError("Class sequence minima must be nonnegative integers by split")
        if sum(requested.values()) > len(support.get(cls, set())):
            raise ValueError("Insufficient independent sequences for the requested minima")
    locked = set().union(*(sequences for sequences in support.values() if len(sequences) == 1))
    available = sorted(set(sequence_counts) - locked)
    val_count = max(1, round(len(sequence_counts) * ratios["val"]))
    test_count = max(1, round(len(sequence_counts) * ratios["test"]))
    if len(available) < val_count + test_count or len(sequence_counts) <= val_count + test_count:
        raise ValueError("Not enough independent sequences for the requested class coverage")
    total_images = sum(sequence_images.values())
    best, best_score = None, float("inf")
    totals = Counter(
        {cls: sum(counts.get(cls, 0) for counts in sequence_counts.values()) for cls in classes}
    )
    for _ in range(trials):
        shuffled = list(rng.permutation(available))
        assignment = dict.fromkeys(sequence_counts, "train")
        assignment.update(dict.fromkeys(shuffled[:val_count], "val"))
        assignment.update(dict.fromkeys(shuffled[val_count : val_count + test_count], "test"))
        if any(
            sum(assignment[seq] == split for seq in support.get(cls, set())) < minimum
            for cls, requested in minima.items()
            for split, minimum in requested.items()
        ):
            continue
        if any(
            not (
                {"train", "val", "test"}
                if len(sequences) >= 3
                else {"train", "val"}
                if len(sequences) == 2
                else {"train"}
            )
            <= {assignment[seq] for seq in sequences}
            for sequences in support.values()
        ):
            continue
        score = sum(
            (
                sum(sequence_images[seq] for seq in assignment if assignment[seq] == split)
                / total_images
                - ratios[split]
            )
            ** 2
            for split in splits
        )
        score += sum(
            (
                sum(
                    sequence_counts[seq].get(cls, 0)
                    for seq in assignment
                    if assignment[seq] == split
                )
                / totals[cls]
                - ratios[split]
            )
            ** 2
            for cls in classes
            if len(support[cls]) >= 3
            for split in splits
        )
        if score < best_score:
            best, best_score = assignment, score
    if best is None:
        raise ValueError(
            "No candidate met whole-sequence class coverage; review the split constraints"
        )
    return dict(sorted(best.items()))
