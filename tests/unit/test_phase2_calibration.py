"""Regression checks before fresh Phase 2 measurements."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from asg.perception.calibration import IsotonicCalibrator, collect_split_detections


def test_isotonic_equal_scores_share_probability():
    scores = np.array([0.2, 0.2, 0.8, 0.8])
    labels = np.array([1, 0, 1, 0])
    fitted = IsotonicCalibrator().fit(scores, labels)
    assert fitted.predict(scores) == pytest.approx([0.5] * 4)
    reversed_fit = IsotonicCalibrator().fit(scores[::-1], labels[::-1])
    assert fitted.predict(scores) == pytest.approx(reversed_fit.predict(scores))


def test_collector_keeps_classes_aligned_with_sorted_scores(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = images / "sequence_frame.jpg"
    cv2.imwrite(str(image), np.zeros((20, 20, 3), dtype=np.uint8))
    (labels / "sequence_frame.txt").write_text("1 0.5 0.5 0.5 0.5\n")
    boxes = SimpleNamespace(
        xyxy=torch.tensor([[5.0, 5.0, 15.0, 15.0], [5.0, 5.0, 15.0, 15.0]]),
        conf=torch.tensor([0.2, 0.9]),
        cls=torch.tensor([0.0, 1.0]),
    )

    class Boxes:
        def __len__(self):
            return 2

    wrapped = Boxes()
    wrapped.xyxy, wrapped.conf, wrapped.cls = boxes.xyxy, boxes.conf, boxes.cls
    data = collect_split_detections(
        lambda *args, **kwargs: [SimpleNamespace(boxes=wrapped)], [image], record_frames=True
    )
    assert data["classes"].tolist() == [1, 0]
    assert data["labels"].tolist() == [1, 0]
    assert data["frames"][0]["classes"] == [1, 0]
    with pytest.raises(FileNotFoundError):
        collect_split_detections(None, [tmp_path / "missing.jpg"])
