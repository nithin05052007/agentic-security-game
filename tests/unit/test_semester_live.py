"""Frame-to-grid integration tests; no mocked predictions are presented as evidence."""

from asg.semester.live import detections_to_scenario


def test_real_score_mapping_replaces_synthetic_inputs_and_clamps_edges():
    scenario = {
        "rows": 2,
        "cols": 2,
        "base": 0,
        "budget": 2,
        "patrol_units": 1,
        "seed": 17,
        "obstacles": [],
        "threat": [0.9] * 4,
        "animal_value": [10] * 4,
    }
    # Artificial boxes are a unit-test fixture, not measured detector results.
    detections = [
        {"box": [80, 80, 100, 100], "class_name": "human", "confidence": 0.8},
        {"box": [0, 0, 20, 20], "class_name": "elephant", "confidence": 0.5},
    ]
    mapped = detections_to_scenario(scenario, detections, 100, 100, 0.05)
    assert mapped["threat"] == [0.05, 0.05, 0.05, 0.8]
    assert mapped["animal_value"] == [5.5, 1, 1, 1]
    assert scenario["threat"] == [0.9] * 4
    assert mapped["mapping"]["background_threat"] == 0.05


def test_empty_detection_frame_keeps_explicit_assumed_baseline():
    scenario = {
        "rows": 2,
        "cols": 2,
        "base": 0,
        "budget": 2,
        "patrol_units": 1,
        "seed": 17,
        "obstacles": [3],
        "threat": [0.9] * 4,
        "animal_value": [10] * 4,
    }
    mapped = detections_to_scenario(scenario, [], 100, 100, 0.05)
    assert mapped["threat"] == [0.05] * 4
    assert mapped["animal_value"] == [1] * 4
    assert mapped["obstacles"] == [3]
