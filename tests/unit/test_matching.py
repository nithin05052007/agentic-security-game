"""Unit tests for detection-to-ground-truth matching and calibration metrics."""

import json
from pathlib import Path

import numpy as np
import pytest

from asg.perception.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    _load_manifest_image_paths,
    compute_box_iou,
    compute_brier_score,
    compute_ece,
    compute_nll,
    load_platt_calibrator,
    match_detections_to_ground_truth,
)


def test_compute_box_iou_exact_and_disjoint():
    """Verify IoU is 1.0 for identical boxes and 0.0 for disjoint boxes."""
    b1 = np.array([10.0, 10.0, 50.0, 50.0])
    b2 = np.array([10.0, 10.0, 50.0, 50.0])
    assert np.isclose(compute_box_iou(b1, b2), 1.0)

    # Disjoint boxes
    b3 = np.array([100.0, 100.0, 150.0, 150.0])
    assert compute_box_iou(b1, b3) == 0.0

    # Half overlap: box of area 40x40 (1600), overlap 20x40 (800), union = 2400 -> IoU = 1/3
    b4 = np.array([30.0, 10.0, 70.0, 50.0])
    expected_iou = 800.0 / 2400.0
    assert np.isclose(compute_box_iou(b1, b4), expected_iou)


def test_match_detections_greedy_and_classes():
    """Verify greedy matching assigns each GT to highest-scoring prediction with matching class."""
    gt_boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],  # GT 0: Human
            [60.0, 60.0, 100.0, 100.0],  # GT 1: Elephant
        ]
    )
    gt_classes = np.array([3, 1])

    pred_boxes = np.array(
        [
            [12.0, 11.0, 51.0, 49.0],  # High IoU with GT 0, Human, Conf 0.9 -> TP
            [10.0, 10.0, 48.0, 50.0],  # High IoU with GT 0, Human, Conf 0.7 -> Duplicate FP
            [62.0, 60.0, 98.0, 100.0],  # High IoU with GT 1, Elephant, Conf 0.85 -> TP
            [200.0, 200.0, 250.0, 250.0],  # Background false alarm, Conf 0.6 -> FP
        ]
    )
    pred_classes = np.array([3, 3, 1, 3])
    pred_scores = np.array([0.9, 0.7, 0.85, 0.6])

    labels, sorted_scores, fn_count = match_detections_to_ground_truth(
        pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes, iou_threshold=0.5
    )

    assert len(labels) == 4
    # Highest scoring match for human (0.9) is TP (1)
    # 0.85 elephant is TP (1)
    # 0.7 human is FP (0) because GT 0 was already consumed
    # 0.6 background is FP (0)
    assert labels[0] == 1  # 0.90
    assert labels[1] == 1  # 0.85
    assert labels[2] == 0  # 0.70
    assert labels[3] == 0  # 0.60
    assert fn_count == 0


def test_match_detections_class_mismatch():
    """Verify high-IoU box of wrong class is marked as False Positive."""
    gt_boxes = np.array([[10.0, 10.0, 50.0, 50.0]])
    gt_classes = np.array([3])  # Human

    pred_boxes = np.array([[10.0, 10.0, 50.0, 50.0]])
    pred_classes = np.array([1])  # Elephant (wrong class)
    pred_scores = np.array([0.95])

    labels, sorted_scores, fn_count = match_detections_to_ground_truth(
        pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes, iou_threshold=0.5
    )

    assert labels[0] == 0  # FP due to class mismatch
    assert fn_count == 1  # GT was not matched


def test_platt_calibrator_monotonicity():
    """Verify Platt calibrator is strictly monotonic and outputs valid probabilities."""
    scores = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1, 1])

    calibrator = PlattCalibrator().fit(scores, labels)
    preds = calibrator.predict(scores)

    assert len(preds) == len(scores)
    assert np.all(preds >= 1e-4)
    assert np.all(preds <= 1.0 - 1e-4)
    # Verify strict monotonicity
    assert np.all(np.diff(preds) >= 0.0)


def test_isotonic_calibrator_monotonicity():
    """Verify Isotonic calibrator outputs non-decreasing step probabilities."""
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9])
    labels = np.array([0, 1, 0, 1, 1, 0, 1])

    calibrator = IsotonicCalibrator().fit(scores, labels)
    preds = calibrator.predict(scores)

    assert len(preds) == len(scores)
    assert np.all(preds >= 1e-4)
    assert np.all(preds <= 1.0 - 1e-4)
    # Verify non-decreasing monotonicity
    assert np.all(np.diff(preds) >= -1e-6)


def test_ece_perfect_and_miscalibrated():
    """Verify ECE is 0 for perfectly calibrated predictions and high for overconfident errors."""
    # Perfect calibration: confidence 0.5 with exactly 50% accuracy
    perfect_conf = np.full(100, 0.5)
    perfect_labels = np.array([1, 0] * 50)
    ece_perf = compute_ece(perfect_conf, perfect_labels, num_bins=10)
    assert np.isclose(ece_perf, 0.0, atol=1e-3)

    # Completely overconfident: confidence 0.99 with all incorrect labels (0)
    bad_conf = np.full(100, 0.99)
    bad_labels = np.zeros(100, dtype=int)
    ece_bad = compute_ece(bad_conf, bad_labels, num_bins=10)
    assert np.isclose(ece_bad, 0.99, atol=1e-3)


def test_brier_and_nll_metrics():
    """Verify Brier score and NLL behave correctly."""
    confs = np.array([0.9, 0.1])
    labels = np.array([1, 0])
    brier = compute_brier_score(confs, labels)
    assert np.isclose(brier, ((0.9 - 1) ** 2 + (0.1 - 0) ** 2) / 2.0)
    assert brier < 0.05

    nll = compute_nll(confs, labels)
    assert nll < 0.15


def test_empty_calibration_metrics_are_undefined():
    """An absent prediction set must not be reported as perfect calibration."""
    empty = np.array([], dtype=float)
    empty_labels = np.array([], dtype=int)
    assert compute_ece(empty, empty_labels) is None
    assert compute_ece(empty, empty_labels, adaptive=True) is None
    assert compute_brier_score(empty, empty_labels) is None
    assert compute_nll(empty, empty_labels) is None


def test_load_platt_calibrator_uses_persisted_parameters(tmp_path: Path):
    """Inference loads exact saved parameters instead of duplicated constants."""
    artifact = tmp_path / "calibration.json"
    artifact.write_text(json.dumps({"platt_params": {"a": 3.0, "b": -2.0}}), encoding="utf-8")
    calibrator = load_platt_calibrator(artifact)
    expected = 1.0 / (1.0 + np.exp(-np.array([[-2.0 + 3.0 * 0.5]])))
    assert np.allclose(calibrator.predict(0.5), expected.ravel())


def test_load_platt_calibrator_rejects_missing_parameters(tmp_path: Path):
    """Missing fitted values fail clearly rather than silently substituting defaults."""
    artifact = tmp_path / "calibration.json"
    artifact.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid platt_params"):
        load_platt_calibrator(artifact)


def test_calibration_split_resolver_reads_authoritative_manifest(tmp_path: Path):
    """E2 input resolution follows the JSON manifest, not stale text exports."""
    image_name = "0000000010_0000000000_0000000001_jpg.rf.test.jpg"
    image_path = tmp_path / "dataset" / "train" / "images" / image_name
    image_path.parent.mkdir(parents=True)
    image_path.touch()
    manifest_path = tmp_path / "data" / "splits" / "manifest_v1.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({"val_images": [image_name]}), encoding="utf-8")
    (manifest_path.parent / "val.txt").write_text("stale path\n", encoding="utf-8")

    assert _load_manifest_image_paths(tmp_path, "val") == [image_path]
