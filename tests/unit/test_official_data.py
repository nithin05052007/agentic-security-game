"""Original annotation, frame curation and sequence-support regressions."""

import numpy as np
import pytest

from asg.data.official import (
    MotBox,
    exclusion_reason,
    normalized_labels,
    read_mot_annotations,
    sample_sequence_frames,
    stratify_sequences,
)


def test_original_human_class_and_unknown_species_are_preserved(tmp_path):
    path = tmp_path / "annotations.csv"
    path.write_text("0,1,0,0,10,20,1,-1,0,0\n0,2,1,2,5,6,0,-1,0,0\n")
    frames = read_mot_annotations(
        path, animal_species_to_yolo={1: 1}, human_class=1, animal_class=0, human_yolo_id=3
    )
    assert frames[0][0].class_id == 3
    assert frames[0][1].class_id is None
    assert exclusion_reason(frames[0], exclude_noisy=True) == "unmapped_annotation_in_frame"
    with pytest.raises(ValueError, match="Unmapped"):
        normalized_labels(frames[0], 100, 100)


def test_bbox_clipping_and_background_have_exact_semantics():
    lines = normalized_labels([MotBox(3, (-10, 0, 30, 20), False)], 100, 100)
    assert list(map(float, lines[0].split())) == pytest.approx([3, 0.1, 0.1, 0.2, 0.2])
    assert normalized_labels([], 100, 100) == []
    with pytest.raises(ValueError, match="intersection"):
        normalized_labels([MotBox(3, (101, 0, 10, 10), False)], 100, 100)


def test_uniform_sampling_keeps_rare_observed_class(tmp_path):
    records = [
        (tmp_path / f"{index:04d}.jpg", [] if index != 37 else [MotBox(3, (0, 0, 1, 1), False)])
        for index in range(100)
    ]
    sampled = sample_sequence_frames(records, maximum=5)
    assert len(sampled) == 5
    assert len({record[0] for record in sampled}) == 5
    assert any(box.class_id == 3 for _, boxes in sampled for box in boxes)


def test_sequence_stratification_preserves_independent_support():
    counts = {str(index): {1: 10, 3: 10} for index in range(8)}
    counts["0"][2] = 1  # This species has only one video and must stay train.
    kwargs = {"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "trials": 300}
    first = stratify_sequences(
        counts, dict.fromkeys(counts, 10), rng=np.random.default_rng(17), **kwargs
    )
    assert first == stratify_sequences(
        counts, dict.fromkeys(counts, 10), rng=np.random.default_rng(17), **kwargs
    )
    assert first["0"] == "train"
    assert set(first.values()) == {"train", "val", "test"}
    assert set(first) == set(counts)


def test_independent_sequence_minima_are_enforced():
    counts = {str(index): {3: 10} for index in range(9)}
    minima = {3: {"train": 3, "val": 2, "test": 2}}
    assignment = stratify_sequences(
        counts,
        dict.fromkeys(counts, 10),
        ratios={"train": 5 / 9, "val": 2 / 9, "test": 2 / 9},
        rng=np.random.default_rng(17),
        trials=100,
        minimum_sequences=minima,
    )
    assert sum(split == "val" for split in assignment.values()) >= 2
    assert sum(split == "test" for split in assignment.values()) >= 2
    with pytest.raises(ValueError, match="Insufficient"):
        stratify_sequences(
            {"one": {3: 1}},
            {"one": 1},
            ratios={"train": 0.7, "val": 0.15, "test": 0.15},
            rng=np.random.default_rng(17),
            trials=100,
            minimum_sequences=minima,
        )
