"""COCO object-area metrics using official matching/ignore rules (SPEC §4)."""

from __future__ import annotations

import copy
import io
from contextlib import redirect_stdout
from typing import Any

import numpy as np
from pycocotools.coco import COCO  # type: ignore[import-untyped]
from pycocotools.cocoeval import COCOeval  # type: ignore[import-untyped]


def evaluate_coco(
    ground_truth: dict[str, Any],
    predictions: list[dict[str, Any]],
    *,
    image_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compute COCO AP and area AP, preserving null for unsupported categories/areas.

    Implements SPEC §4 with the COCO API's IoU 0.50:0.95, 101 recall points,
    native-image bbox area ranges, and 100 maximum detections. The area evaluator
    ignores out-of-range GT and unmatched out-of-range predictions; filtering GT
    alone would incorrectly count other-size predictions as false positives.

    Args:
        ground_truth: COCO-format boxes, images and categories in original pixels.
        predictions: COCO-format scored boxes with matching image/category IDs.
        image_ids: Optional independently identified subset; empty means no data.

    Returns:
        AP by object area, support and evaluator settings, plus diagnostic output.
    """
    log = io.StringIO()
    with redirect_stdout(log):
        gt = COCO()
        gt.dataset = copy.deepcopy(ground_truth)
        gt.dataset.setdefault("info", {})
        gt.createIndex()
        known = set(gt.getImgIds())
        selected = sorted(known if image_ids is None else set(image_ids))
        if not set(selected) <= known:
            raise ValueError("COCO subset contains unknown image IDs")
        if any(prediction["image_id"] not in known for prediction in predictions):
            raise ValueError("Prediction contains unknown image ID")
        if predictions:
            dt = gt.loadRes(copy.deepcopy(predictions))
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt.dataset["images"],
                "categories": gt.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = selected
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval.get("precision")

    def average(area: str, *, iou50: bool = False) -> float | None:
        if precision is None or not selected:
            return None
        index = evaluator.params.areaRngLbl.index(area)
        values = precision[0 : 1 if iou50 else len(evaluator.params.iouThrs), :, :, index, -1]
        valid = values[values >= 0]
        return float(np.mean(valid)) if valid.size else None

    return {
        "evaluator": "pycocotools.COCOeval bbox",
        "image_count": len(selected),
        "ground_truth_count": sum(
            ann["image_id"] in selected for ann in ground_truth["annotations"]
        ),
        "mAP50": average("all", iou50=True),
        "mAP50_95": average("all"),
        "AP_by_area": {label: average(label) for label in ("small", "medium", "large")},
        "area_ranges_pixels_squared": dict(
            zip(evaluator.params.areaRngLbl, evaluator.params.areaRng, strict=True)
        ),
        "max_detections": 100,
        "scope": "COCO matching and area-ignore rules; differs from SDK AP integration",
        "diagnostic_log": log.getvalue(),
    }
