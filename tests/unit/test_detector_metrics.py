"""Detector AP reporting regressions using the installed Ultralytics metric API."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from asg.perception import detector


def test_per_class_ap_uses_measured_rows_and_correct_iou(monkeypatch, tmp_path) -> None:
    """AP50 differs from IoU-averaged AP; absent-class means must not be reported."""
    box = SimpleNamespace(
        map50=0.8,
        map=0.4,
        mp=0.7,
        mr=0.6,
        maps=np.array([0.4, 0.3, 0.4, 0.4, 0.5]),
        ap50=np.array([0.9, 0.7]),
        ap=np.array([0.3, 0.5]),
        ap_class_index=np.array([1, 4]),
    )
    metrics = SimpleNamespace(
        box=box,
        nt_per_class=np.array([0, 2, 0, 0, 3]),
        speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 1.0},
    )
    model = Mock()
    model.names = {0: "dog", 1: "elephant", 2: "giraffe", 3: "human", 4: "lion"}
    model.val.return_value = metrics
    monkeypatch.setattr(detector, "YOLO", lambda _: model)
    result = detector.evaluate_detector(tmp_path / "stub.pt", tmp_path / "data.yaml", conf=0.12)
    assert result["per_class_AP50"] == {
        "dog": None,
        "elephant": 0.9,
        "giraffe": None,
        "human": None,
        "lion": 0.7,
    }
    assert result["per_class_AP50_95"]["elephant"] == 0.3
    assert result["per_class_AP50_95"]["lion"] == 0.5
    assert result["per_class_ground_truth_count"]["human"] == 0
    assert result["conf_threshold"] == 0.12
    assert model.val.call_args.kwargs["conf"] == 0.12


def test_no_measured_classes_produces_no_per_class_ap(monkeypatch, tmp_path) -> None:
    box = SimpleNamespace(
        map50=0.0,
        map=0.0,
        mp=0.0,
        mr=0.0,
        ap50=[],
        ap=[],
        ap_class_index=[],
    )
    model = Mock()
    model.names = {0: "human"}
    model.val.return_value = SimpleNamespace(box=box, nt_per_class=np.array([0]), speed={})
    monkeypatch.setattr(detector, "YOLO", lambda _: model)
    result = detector.evaluate_detector(tmp_path / "stub.pt", tmp_path / "data.yaml")
    assert result["per_class_AP50"]["human"] is None
    assert result["per_class_AP50_95"]["human"] is None
    assert result["metrics"]["mAP50"] is None
    assert result["metrics"]["precision"] is None
    assert result["latency_ms"]["total"] is None
    assert result["latency_ms"]["fps"] is None


def test_raw_curves_and_confusion_are_serializable(monkeypatch, tmp_path) -> None:
    import json

    model = Mock()
    model.names = {0: "human"}
    model.val.return_value = SimpleNamespace(
        box=SimpleNamespace(
            map50=0.0, map=0.0, mp=0.0, mr=0.0, ap50=[0.0], ap=[0.0], ap_class_index=[0]
        ),
        nt_per_class=np.array([2]),
        speed={"inference": float("nan")},
        curves_results=[[np.array([0.0, 1.0]), np.array([[1.0, 0.0]]), "Recall", "Precision"]],
        confusion_matrix=SimpleNamespace(matrix=np.array([[0, 1], [2, 0]])),
    )
    monkeypatch.setattr(detector, "YOLO", lambda _: model)
    result = detector.evaluate_detector(
        tmp_path / "stub.pt",
        tmp_path / "data.yaml",
        output_dir=tmp_path / "evaluation",
        options={"plots": True},
        expected_names=["human"],
    )
    assert result["metrics"]["mAP50"] == 0.0
    assert result["metrics"]["f1_score"] == 0.0
    assert result["curves"][0]["y"] == [[1.0, 0.0]]
    assert result["curve_class_ids"] == [0]
    assert result["confusion_matrix"]["matrix"] == [[0, 1], [2, 0]]
    assert result["latency_ms"]["inference"] is None
    json.dumps(result, allow_nan=False)


def test_wrong_class_order_rejected_before_validation(monkeypatch, tmp_path) -> None:
    import pytest

    model = Mock()
    model.names = {0: "lion", 1: "human"}
    monkeypatch.setattr(detector, "YOLO", lambda _: model)
    with pytest.raises(ValueError, match="class order"):
        detector.evaluate_detector(
            tmp_path / "stub.pt", tmp_path / "data.yaml", expected_names=["human", "lion"]
        )
    model.val.assert_not_called()
