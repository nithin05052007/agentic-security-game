"""Known-box checks for COCO area/ignore behavior, independent of any detector."""

import pytest

from asg.perception.coco_metrics import evaluate_coco


def test_area_ignore_does_not_penalize_other_size_false_positives():
    gt = {
        "images": [{"id": 1}],
        "categories": [{"id": 1}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 10, 10],
                "area": 100,
                "iscrowd": 0,
            }
        ],
    }
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [100, 100, 200, 200], "score": 0.99},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
    ]
    result = evaluate_coco(gt, predictions)
    assert result["AP_by_area"]["small"] == pytest.approx(1.0)
    assert result["mAP50"] < 1.0  # The large unmatched box still is an overall FP.
    assert result["AP_by_area"]["medium"] is None
    assert result["AP_by_area"]["large"] is None


def test_no_predictions_means_zero_for_present_gt_and_null_for_absent_area():
    gt = {
        "images": [{"id": 1}],
        "categories": [{"id": 1}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 100, 100],
                "area": 10000,
                "iscrowd": 0,
            }
        ],
    }
    result = evaluate_coco(gt, [])
    assert result["mAP50"] == 0.0
    assert result["AP_by_area"]["large"] == 0.0
    assert result["AP_by_area"]["small"] is None
    assert evaluate_coco(gt, [], image_ids=[])["mAP50"] is None
