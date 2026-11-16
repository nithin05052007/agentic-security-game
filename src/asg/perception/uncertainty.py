"""Uncertainty estimation and noise corruption utilities for aerial thermal perception.

Reference:
    SPEC.md §5: "Epistemic uncertainty: deep ensemble of the 3 training seeds
    (or test-time augmentation if ensemble is too slow); uncertainty = variance
    of calibrated p across members. Replace legacy sigma = 1 - max C everywhere."
"""

from typing import Any

import cv2
import numpy as np

from asg.perception.calibration import compute_box_iou


def inject_thermal_noise(
    image: np.ndarray, sigma: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Inject zero-mean Gaussian sensor noise into thermal image.

    Args:
        image: Input uint8 image array (H, W, C) in [0, 255].
        sigma: Noise standard deviation fraction relative to dynamic range (e.g. 0.0 to 0.5).
        rng: Optional NumPy Generator for deterministic noise.

    Returns:
        Perturbed uint8 image array clipped to [0, 255].
    """
    if sigma <= 0.0:
        return image.copy()

    if rng is None:
        rng = np.random.default_rng(42)

    noise_std = 255.0 * sigma
    noise = rng.normal(loc=0.0, scale=noise_std, size=image.shape)
    perturbed = np.clip(image.astype(np.float32) + noise, 0.0, 255.0)
    result: np.ndarray = np.asarray(perturbed, dtype=np.uint8)
    return result


def run_tta_uncertainty(
    model: Any,
    image_bgr: np.ndarray,
    conf_thresh: float = 0.15,
) -> list[dict[str, Any]]:
    """Estimate epistemic detection uncertainty using Test-Time Augmentation (TTA).

    Runs inference across original and horizontally flipped image views, matches
    corresponding detections, and computes mean confidence and cross-view variance.

    Args:
        model: Loaded YOLO model.
        image_bgr: BGR uint8 input image.
        conf_thresh: Detection confidence threshold.

    Returns:
        List of detection dictionaries with 'box', 'class_id', 'conf_mean', 'conf_std'.
    """
    h, w = image_bgr.shape[:2]

    # View 1: Original
    res_orig = model(image_bgr, conf=conf_thresh, verbose=False)[0]

    # View 2: Horizontal Flip
    flipped_img = cv2.flip(image_bgr, 1)
    res_flip = model(flipped_img, conf=conf_thresh, verbose=False)[0]

    detections: list[dict[str, Any]] = []

    # Parse View 1
    if hasattr(res_orig, "boxes") and len(res_orig.boxes) > 0:
        boxes_v1 = res_orig.boxes.xyxy.cpu().numpy()
        confs_v1 = res_orig.boxes.conf.cpu().numpy()
        clss_v1 = res_orig.boxes.cls.cpu().numpy().astype(int)
    else:
        boxes_v1 = np.empty((0, 4))
        confs_v1 = np.empty(0)
        clss_v1 = np.empty(0, dtype=int)

    # Parse View 2
    if hasattr(res_flip, "boxes") and len(res_flip.boxes) > 0:
        raw_boxes_flip = res_flip.boxes.xyxy.cpu().numpy()
        boxes_v2 = np.zeros_like(raw_boxes_flip)
        boxes_v2[:, 0] = w - raw_boxes_flip[:, 2]
        boxes_v2[:, 1] = raw_boxes_flip[:, 1]
        boxes_v2[:, 2] = w - raw_boxes_flip[:, 0]
        boxes_v2[:, 3] = raw_boxes_flip[:, 3]
        confs_v2 = res_flip.boxes.conf.cpu().numpy()
        clss_v2 = res_flip.boxes.cls.cpu().numpy().astype(int)
    else:
        boxes_v2 = np.empty((0, 4))
        confs_v2 = np.empty(0)
        clss_v2 = np.empty(0, dtype=int)

    matched_v2 = set()

    for _, (b1, c1, cls1) in enumerate(zip(boxes_v1, confs_v1, clss_v1, strict=False)):
        best_iou = 0.0
        best_v2_idx = -1
        for j, (b2, cls2) in enumerate(zip(boxes_v2, clss_v2, strict=False)):
            if j in matched_v2 or cls1 != cls2:
                continue
            iou = compute_box_iou(b1, b2)
            if iou > best_iou:
                best_iou = iou
                best_v2_idx = j

        if best_iou >= 0.4 and best_v2_idx >= 0:
            matched_v2.add(best_v2_idx)
            c2 = confs_v2[best_v2_idx]
            scores = [float(c1), float(c2)]
        else:
            scores = [float(c1), 0.0]

        mean_c = float(np.mean(scores))
        std_c = float(np.std(scores))
        detections.append(
            {
                "box": b1.tolist(),
                "class_id": int(cls1),
                "conf_mean": mean_c,
                "conf_std": std_c,
                "epistemic_uncertainty": std_c,
            }
        )

    return detections
