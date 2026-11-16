"""Empirical estimation of Bayesian belief filter parameters from validation split.

Estimates:
- pi: Pre-test true positive prevalence among emitted detection boxes: TP / (TP + FP).
- s: Per-observation sensor sensitivity: TP / (TP + FN).
- f: Per-observation false-alarm rate per grid cell: FP / (num_cells * num_frames).

Reference: SPEC §6, TASKS Phase 4 Task 3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ultralytics import YOLO  # type: ignore[attr-defined]

from asg.perception.calibration import collect_split_detections
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger

logger = get_logger(__name__)


def estimate_belief_parameters(
    grid_size: int = 10,
    conf_thresh: float = 0.15,
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Estimate pi, s, and f from the validation split.

    Args:
        grid_size: Spatial grid dimension (grid_size x grid_size).
        conf_thresh: Confidence threshold for detector boxes.
        iou_thresh: IoU threshold for matching against ground truth.

    Returns:
        Dictionary containing estimated empirical parameters.
    """
    root = get_repo_root()
    weights_path = root / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt"
    val_txt = root / "data" / "splits" / "val.txt"

    if not weights_path.exists():
        raise FileNotFoundError(f"Detector weights not found at {weights_path}")
    if not val_txt.exists():
        raise FileNotFoundError(f"Validation split not found at {val_txt}")

    with open(val_txt, encoding="utf-8") as f:
        val_paths = [Path(line.strip()) for line in f if line.strip()]

    logger.info("Loading detector model from %s", weights_path)
    model = YOLO(str(weights_path))

    logger.info("Evaluating on Validation Split (%d frames)...", len(val_paths))
    val_data = collect_split_detections(
        model,
        val_paths,
        iou_threshold=iou_thresh,
        noise_sigma=0.0,
    )

    total_tp = int(val_data["total_tp"])
    total_fp = int(val_data["total_fp"])
    total_gt = int(val_data["total_gt"])
    total_boxes = total_tp + total_fp
    num_frames = len(val_paths)
    num_cells = grid_size * grid_size

    # Prevalence pi
    pi = float(total_tp / total_boxes) if total_boxes > 0 else 0.5
    # Sensitivity s
    sensitivity = float(total_tp / total_gt) if total_gt > 0 else 0.5
    # False alarm rate per cell f
    false_alarm = (
        float(total_fp / (num_cells * num_frames)) if (num_cells * num_frames) > 0 else 0.01
    )

    results = {
        "dataset": "BIRDSAI Validation Split (zero-leakage sequence split)",
        "num_frames": num_frames,
        "grid_size": grid_size,
        "num_cells": num_cells,
        "conf_threshold": conf_thresh,
        "iou_threshold": iou_thresh,
        "total_gt": total_gt,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_emitted_boxes": total_boxes,
        "pi": round(pi, 4),
        "sensitivity": round(sensitivity, 4),
        "false_alarm": round(false_alarm, 6),
        "fp_per_frame": round(float(total_fp / num_frames), 4),
    }

    # Save to data/calibration/belief_params.json
    out_dir = root / "data" / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "belief_params.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved estimated belief filter parameters to %s: %s", out_file, results)
    return results


if __name__ == "__main__":
    params = estimate_belief_parameters()
    print("Estimated Parameters:", json.dumps(params, indent=2))
