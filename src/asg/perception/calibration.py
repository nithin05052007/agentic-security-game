"""Detection probability calibration, matching, and calibration metrics.

References:
    Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.
    SPEC.md §5 (Calibration and uncertainty).
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from asg.data.splits import load_split_image_paths

logger = logging.getLogger(__name__)


def compute_box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute Intersection over Union (IoU) of two boxes in [xmin, ymin, xmax, ymax] format.

    Args:
        box_a: [xmin, ymin, xmax, ymax]
        box_b: [xmin, ymin, xmax, ymax]

    Returns:
        IoU value in [0.0, 1.0].
    """
    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])

    intersection_w = max(0.0, x_max - x_min)
    intersection_h = max(0.0, y_max - y_min)
    intersection_area = intersection_w * intersection_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])

    union_area = area_a + area_b - intersection_area
    if union_area <= 0.0:
        return 0.0
    return float(intersection_area / union_area)


def match_detections_to_ground_truth(
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iou_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Match predicted bounding boxes against ground-truth boxes per class using greedy IoU.

    Predictions are sorted descending by score. Each ground-truth box is matched
    at most once to the highest-scoring prediction with IoU >= iou_threshold and
    matching class.

    Args:
        pred_boxes: Array of shape (M, 4) in [xmin, ymin, xmax, ymax] format.
        pred_classes: Integer class IDs of shape (M,).
        pred_scores: Confidence scores of shape (M,).
        gt_boxes: Ground truth boxes of shape (K, 4).
        gt_classes: Ground truth class IDs of shape (K,).
        iou_threshold: Minimum IoU to qualify as a True Positive (default: 0.5).

    Returns:
        tuple of:
            labels: Binary array of shape (M,) where 1 = True Positive, 0 = False Positive.
            scores: Sorted prediction scores of shape (M,).
            unmatched_gt_count: Count of GT boxes not detected (False Negatives).
    """
    num_preds = len(pred_boxes)
    if num_preds == 0:
        return np.array([], dtype=int), np.array([], dtype=float), len(gt_boxes)

    # Sort predictions by score descending
    sort_idx = np.argsort(-pred_scores, kind="stable")
    sorted_boxes = pred_boxes[sort_idx]
    sorted_classes = pred_classes[sort_idx]
    sorted_scores = pred_scores[sort_idx]

    labels = np.zeros(num_preds, dtype=int)
    matched_gt_indices: set[int] = set()

    for p_idx in range(num_preds):
        p_box = sorted_boxes[p_idx]
        p_cls = sorted_classes[p_idx]

        best_iou = 0.0
        best_gt_idx = -1

        for g_idx in range(len(gt_boxes)):
            if g_idx in matched_gt_indices:
                continue
            if gt_classes[g_idx] != p_cls:
                continue

            iou = compute_box_iou(p_box, gt_boxes[g_idx])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            labels[p_idx] = 1
            matched_gt_indices.add(best_gt_idx)

    unmatched_gt = len(gt_boxes) - len(matched_gt_indices)
    return labels, sorted_scores, unmatched_gt


class PlattCalibrator:
    """Parametric Platt calibrator: P(TP|s) = sigmoid(a * s + b).

    Guarantees monotonic scaling with a >= 0.
    """

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a: float = float(a)
        self.b: float = float(b)
        self.is_fitted: bool = True

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        """Fit parameters a and b using maximum likelihood on validation detections."""
        if len(scores) == 0:
            self.is_fitted = True
            return self

        # Objective: Binary negative log-likelihood with L2 regularization
        def nll_loss(params: np.ndarray) -> float:
            a, b = params[0], params[1]
            logits = a * scores + b
            # Numerically stable log-sigmoid
            loss = np.logaddexp(0.0, logits) - labels * logits
            reg = 0.01 * (a**2 + b**2)
            return float(np.mean(loss) + reg)

        # Constraint: a >= 0 (strictly monotone non-decreasing)
        res = minimize(nll_loss, x0=np.array([1.0, 0.0]), bounds=[(0.0, None), (None, None)])
        self.a = float(res.x[0])
        self.b = float(res.x[1])
        self.is_fitted = True
        return self

    def predict(self, scores: np.ndarray | float | list[float]) -> np.ndarray:
        """Transform raw detector scores to calibrated true-positive probabilities."""
        s = np.atleast_1d(scores)
        if not self.is_fitted or len(s) == 0:
            return np.clip(s, 1e-4, 1.0 - 1e-4)
        logits = self.a * s + self.b
        calibrated: np.ndarray = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return np.clip(calibrated, 1e-4, 1.0 - 1e-4)


def load_platt_calibrator(path: Path | None = None) -> PlattCalibrator:
    """Load the persisted Platt calibrator shared by inference and simulation.

    Args:
        path: Calibration artifact path. Defaults to the repository's detector noise table.

    Raises:
        FileNotFoundError: If the calibration artifact is absent.
        ValueError: If the artifact lacks finite, valid Platt parameters.
    """
    if path is None:
        from asg.utils.config import get_repo_root

        path = get_repo_root() / "data" / "calibration" / "detector_noise_tables.json"
    if not path.exists():
        raise FileNotFoundError(f"Platt calibration artifact not found: {path}")

    with path.open(encoding="utf-8") as f:
        artifact = json.load(f)
    if "split_manifest_sha256" not in artifact:
        logger.warning(
            "Calibration artifact %s has no split-manifest provenance; its fit split cannot be verified",
            path,
        )
    method = artifact.get("deployment_calibrator", "platt")
    if method != "platt":
        raise ValueError(f"Unsupported deployment calibrator {method!r} in {path}")
    params = artifact.get("platt_params")
    if not isinstance(params, dict) or "a" not in params or "b" not in params:
        raise ValueError(f"Calibration artifact has no valid platt_params: {path}")
    a = float(params["a"])
    b = float(params["b"])
    if not np.isfinite(a) or not np.isfinite(b) or a < 0.0:
        raise ValueError(f"Calibration artifact contains invalid Platt parameters: {path}")
    return PlattCalibrator(a=a, b=b)


class IsotonicCalibrator:
    """Non-parametric isotonic regression calibrator using the Pool Adjacent Violators algorithm (PAV)."""

    def __init__(self) -> None:
        self.x_thresholds: np.ndarray = np.array([])
        self.y_values: np.ndarray = np.array([])
        self.is_fitted: bool = False

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        """Fit isotonic piecewise monotone step function."""
        if len(scores) == 0:
            self.is_fitted = True
            return self

        # Sort by scores
        order = np.argsort(scores, kind="stable")
        x = scores[order]
        y = labels[order].astype(float)
        # Equal raw scores represent the same input and must share a fitted value.
        x, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        y = np.bincount(inverse, weights=y) / counts
        w = counts.astype(float)

        # Pool Adjacent Violators algorithm
        blocks: list[dict[str, Any]] = [{"x": [x[i]], "y": y[i], "w": w[i]} for i in range(len(y))]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i]["y"] > blocks[i + 1]["y"]:
                # Pool adjacent blocks
                new_w = blocks[i]["w"] + blocks[i + 1]["w"]
                new_y = (
                    blocks[i]["y"] * blocks[i]["w"] + blocks[i + 1]["y"] * blocks[i + 1]["w"]
                ) / new_w
                new_x = blocks[i]["x"] + blocks[i + 1]["x"]
                blocks[i] = {"x": new_x, "y": new_y, "w": new_w}
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1

        self.x_thresholds = np.array([b["x"][-1] for b in blocks])
        self.y_values = np.array([b["y"] for b in blocks])
        self.is_fitted = True
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Predict calibrated probabilities via step interpolation."""
        if not self.is_fitted or len(self.x_thresholds) == 0 or len(scores) == 0:
            return np.clip(scores, 1e-4, 1.0 - 1e-4)
        indices = np.searchsorted(self.x_thresholds, scores)
        indices = np.clip(indices, 0, len(self.y_values) - 1)
        return np.clip(self.y_values[indices], 1e-4, 1.0 - 1e-4)


def compute_ece(
    confidences: np.ndarray, labels: np.ndarray, num_bins: int = 15, adaptive: bool = False
) -> float | None:
    """Compute Expected Calibration Error (ECE).

    Args:
        confidences: Predicted confidence / probability array in [0, 1].
        labels: Ground truth binary labels (0 or 1).
        num_bins: Number of bins (default: 15).
        adaptive: If True, uses equal-frequency quantile bins; else equal-width bins.

    Returns:
        Scalar ECE value in [0.0, 1.0], or None when there are no predictions.
    """
    n = len(confidences)
    if n == 0:
        return None

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, num_bins + 1)
        bin_edges = np.quantile(confidences, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0001
        bin_edges = np.unique(bin_edges)
        actual_bins = len(bin_edges) - 1
    else:
        bin_edges = np.linspace(0.0, 1.0001, num_bins + 1)
        actual_bins = num_bins

    ece = 0.0
    for b in range(actual_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        mask = (confidences >= low) & (confidences < high)
        bin_count = np.sum(mask)

        if bin_count > 0:
            bin_acc = np.mean(labels[mask])
            bin_conf = np.mean(confidences[mask])
            ece += (bin_count / n) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_brier_score(confidences: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute Brier score; return None when there are no predictions."""
    if len(confidences) == 0:
        return None
    return float(np.mean((confidences - labels) ** 2))


def compute_nll(confidences: np.ndarray, labels: np.ndarray, eps: float = 1e-7) -> float | None:
    """Compute binary Negative Log-Likelihood; None when there are no predictions."""
    if len(confidences) == 0:
        return None
    p = np.clip(confidences, eps, 1.0 - eps)
    loss = -(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p))
    return float(np.mean(loss))


def collect_split_detections(
    model: Any,
    image_paths: list[Path],
    iou_threshold: float = 0.5,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    *,
    options: dict[str, Any] | None = None,
    record_frames: bool = False,
) -> dict[str, Any]:
    """Run model on list of images and match with GT labels."""
    import cv2

    from asg.perception.uncertainty import inject_thermal_noise

    all_scores: list[float] = []
    all_labels: list[int] = []
    all_classes: list[int] = []
    total_gt = 0
    total_tp = 0
    total_fp = 0

    tp_scores: list[float] = []
    fp_scores: list[float] = []
    frames: list[dict[str, Any]] = []

    for img_path in image_paths:
        if not img_path.exists():
            raise FileNotFoundError(img_path)

        # Load image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise ValueError(f"Unreadable calibration image: {img_path}")

        # Apply noise if sigma > 0
        if noise_sigma > 0.0:
            img_bgr = inject_thermal_noise(img_bgr, noise_sigma, rng=rng)

        h, w = img_bgr.shape[:2]

        # Load ground truth from sibling labels directory
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        gt_boxes_list = []
        gt_classes_list = []

        if lbl_path.exists():
            with open(lbl_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = (float(v) for v in parts[1:5])
                        xmin = (cx - bw / 2.0) * w
                        ymin = (cy - bh / 2.0) * h
                        xmax = (cx + bw / 2.0) * w
                        ymax = (cy + bh / 2.0) * h
                        gt_boxes_list.append([xmin, ymin, xmax, ymax])
                        gt_classes_list.append(cls_id)

        gt_boxes = np.array(gt_boxes_list, dtype=float) if gt_boxes_list else np.empty((0, 4))
        gt_classes = (
            np.array(gt_classes_list, dtype=int) if gt_classes_list else np.empty(0, dtype=int)
        )
        total_gt += len(gt_boxes)

        # Run model inference
        res = model(img_bgr, **({"conf": 0.15, "verbose": False} | (options or {})))[0]

        if len(res.boxes) > 0:
            pred_boxes = res.boxes.xyxy.cpu().numpy()
            pred_scores = res.boxes.conf.cpu().numpy()
            pred_classes = res.boxes.cls.cpu().numpy().astype(int)
        else:
            pred_boxes = np.empty((0, 4))
            pred_scores = np.empty(0)
            pred_classes = np.empty(0, dtype=int)

        order = np.argsort(-pred_scores, kind="stable")
        pred_boxes, pred_scores, pred_classes = (
            pred_boxes[order],
            pred_scores[order],
            pred_classes[order],
        )

        labels, scores, fn_count = match_detections_to_ground_truth(
            pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes, iou_threshold=iou_threshold
        )
        if record_frames:
            frames.append(
                {
                    "image": img_path.name,
                    "sequence": img_path.name.split("_")[0],
                    "boxes": pred_boxes.tolist(),
                    "scores": scores.tolist(),
                    "classes": pred_classes.tolist(),
                    "labels": labels.tolist(),
                    "gt_boxes": gt_boxes.tolist(),
                    "gt_classes": gt_classes.tolist(),
                    "unmatched_gt": fn_count,
                }
            )

        for score_val, lbl_val, _cls_val in zip(scores, labels, pred_classes, strict=False):
            all_scores.append(float(score_val))
            all_labels.append(int(lbl_val))
            all_classes.append(int(_cls_val))
            if lbl_val == 1:
                tp_scores.append(float(score_val))
                total_tp += 1
            else:
                fp_scores.append(float(score_val))
                total_fp += 1

    scores_arr = np.array(all_scores, dtype=float)
    labels_arr = np.array(all_labels, dtype=int)
    classes_arr = np.array(all_classes, dtype=int)

    sensitivity = float(total_tp / total_gt) if total_gt > 0 else 0.0
    fp_per_frame = float(total_fp / max(1, len(image_paths)))

    return {
        "scores": scores_arr,
        "labels": labels_arr,
        "classes": classes_arr,
        "total_gt": total_gt,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "sensitivity": sensitivity,
        "fp_per_frame": fp_per_frame,
        "tp_scores": tp_scores,
        "fp_scores": fp_scores,
        "frames": frames,
    }


def _load_manifest_image_paths(root: Path, split: str) -> list[Path]:
    """Resolve a named split from the authoritative JSON manifest (SPEC §4)."""
    return load_split_image_paths(root, split)


def run_experiment_e2(output_dir: Path) -> dict[str, Any]:
    """Execute complete Experiment E2 calibration and uncertainty benchmark."""
    import hashlib

    from ultralytics import YOLO  # type: ignore[attr-defined]

    from asg.utils.config import get_repo_root
    from asg.utils.logging import get_logger

    logger = get_logger(__name__)
    root = get_repo_root()
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = root / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt"
    logger.info("Loading detector model from %s", weights_path)
    model = YOLO(str(weights_path))

    # Resolve directly from the authoritative manifest so stale YOLO text exports cannot
    # silently put E2 on a different split.
    val_paths = _load_manifest_image_paths(root, "val")
    test_paths = _load_manifest_image_paths(root, "test")

    logger.info("Collecting baseline detections on Validation Split (%d frames)...", len(val_paths))
    val_data = collect_split_detections(model, val_paths, noise_sigma=0.0)

    logger.info("Fitting Platt and Isotonic Calibrators on Validation Detections...")
    platt = PlattCalibrator().fit(val_data["scores"], val_data["labels"])
    isotonic = IsotonicCalibrator().fit(val_data["scores"], val_data["labels"])

    logger.info("Platt parameters: a=%.4f, b=%.4f", platt.a, platt.b)

    # Noise levels sweep
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    sweep_results: list[dict[str, Any]] = []
    clean_test_detection_count: int | None = None
    simulation_tables: dict[str, Any] = {
        "version": "1.1",
        "description": "Noise-conditioned detector simulation parameters derived from BIRDSAI evaluation; score statistics without observations use explicit placeholders",
        "model": "yolo26n_birdsai",
        "deployment_calibrator": "platt",
        "split_manifest_sha256": hashlib.sha256(
            (root / "data" / "splits" / "manifest_v1.json").read_bytes()
        ).hexdigest(),
        "platt_params": {"a": platt.a, "b": platt.b},
        "noise_levels": {},
    }

    rng = np.random.default_rng(42)

    for sigma in noise_levels:
        logger.info("Evaluating on Test Split at sensor noise sigma=%.1f...", sigma)
        t_data = collect_split_detections(model, test_paths, noise_sigma=sigma, rng=rng)

        test_scores = t_data["scores"]
        test_labels = t_data["labels"]
        if sigma == 0.0:
            clean_test_detection_count = len(test_scores)

        if len(test_scores) > 0:
            calib_platt = platt.predict(test_scores)
            calib_iso = isotonic.predict(test_scores)

            ece_raw = compute_ece(test_scores, test_labels, num_bins=15)
            ece_raw_adapt = compute_ece(test_scores, test_labels, num_bins=15, adaptive=True)
            brier_raw = compute_brier_score(test_scores, test_labels)
            nll_raw = compute_nll(test_scores, test_labels)

            ece_platt = compute_ece(calib_platt, test_labels, num_bins=15)
            ece_platt_adapt = compute_ece(calib_platt, test_labels, num_bins=15, adaptive=True)
            brier_platt = compute_brier_score(calib_platt, test_labels)
            nll_platt = compute_nll(calib_platt, test_labels)

            ece_iso = compute_ece(calib_iso, test_labels, num_bins=15)
            brier_iso = compute_brier_score(calib_iso, test_labels)
            nll_iso = compute_nll(calib_iso, test_labels)
        else:
            ece_raw = ece_raw_adapt = brier_raw = nll_raw = None
            ece_platt = ece_platt_adapt = brier_platt = nll_platt = None
            ece_iso = brier_iso = nll_iso = None

        def rounded(value: float | None) -> float | None:
            return round(value, 4) if value is not None else None

        level_metrics = {
            "sigma": sigma,
            "detections": len(test_scores),
            "metric_status": "undefined_no_detections" if len(test_scores) == 0 else "computed",
            "sensitivity": round(t_data["sensitivity"], 4),
            "fp_per_frame": round(t_data["fp_per_frame"], 4),
            "raw": {
                "ece_15": rounded(ece_raw),
                "ece_adaptive": rounded(ece_raw_adapt),
                "brier": rounded(brier_raw),
                "nll": rounded(nll_raw),
            },
            "platt": {
                "ece_15": rounded(ece_platt),
                "ece_adaptive": rounded(ece_platt_adapt),
                "brier": rounded(brier_platt),
                "nll": rounded(nll_platt),
            },
            "isotonic": {
                "ece_15": rounded(ece_iso),
                "brier": rounded(brier_iso),
                "nll": rounded(nll_iso),
            },
        }
        sweep_results.append(level_metrics)

        # Simulation tables at this noise level
        tp_calib = (
            platt.predict(np.array(t_data["tp_scores"])) if t_data["tp_scores"] else np.array([])
        )
        fp_calib = (
            platt.predict(np.array(t_data["fp_scores"])) if t_data["fp_scores"] else np.array([])
        )

        simulation_tables["noise_levels"][f"sigma_{sigma:.1f}"] = {
            "sensitivity": round(t_data["sensitivity"], 4),
            "tp_score_samples": len(tp_calib),
            "tp_score_stats_status": "observed" if len(tp_calib) else "placeholder_no_samples",
            "fp_score_samples": len(fp_calib),
            "fp_score_stats_status": "observed" if len(fp_calib) else "placeholder_no_samples",
            "fp_rate_per_cell": round(
                t_data["fp_per_frame"] / 100.0, 5
            ),  # normalized to 10x10 grid cell
            "tp_score_mean": round(float(np.mean(tp_calib)), 4) if len(tp_calib) > 0 else 0.5,
            "tp_score_std": round(float(np.std(tp_calib)), 4) if len(tp_calib) > 0 else 0.1,
            "fp_score_mean": round(float(np.mean(fp_calib)), 4) if len(fp_calib) > 0 else 0.2,
            "fp_score_std": round(float(np.std(fp_calib)), 4) if len(fp_calib) > 0 else 0.1,
        }

    # Hash the simulation tables
    table_json_str = json.dumps(simulation_tables, indent=2, sort_keys=True)
    table_hash = hashlib.sha256(table_json_str.encode("utf-8")).hexdigest()
    simulation_tables["sha256_hash"] = table_hash

    # Save to data/calibration/
    calib_data_dir = root / "data" / "calibration"
    calib_data_dir.mkdir(parents=True, exist_ok=True)
    table_file = calib_data_dir / "detector_noise_tables.json"
    with open(table_file, "w", encoding="utf-8") as f:
        f.write(table_json_str)
    logger.info(
        "Saved detector noise simulation table to %s (SHA-256: %s)", table_file, table_hash[:12]
    )

    # Save E2 results to results/E2/
    summary = {
        "experiment": "E2_calibration_uncertainty",
        "description": "Evaluation of probability calibration across sensor noise levels on held-out test split",
        "validation_frames": len(val_paths),
        "validation_detections": len(val_data["scores"]),
        "test_frames": len(test_paths),
        "test_detections_clean": clean_test_detection_count,
        "deployment_calibrator": "platt",
        "calibration_scope": "global_detection_score",
        "split_manifest_sha256": simulation_tables["split_manifest_sha256"],
        "selection_note": "Platt is the persisted inference calibrator; isotonic metrics are a test-set comparison, not a deployment selection criterion.",
        "platt_params": {"a": platt.a, "b": platt.b},
        "noise_sweep": sweep_results,
        "detector_noise_table_sha256": table_hash,
    }
    e2_file = output_dir / "e2_calibration_metrics.json"
    with open(e2_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved E2 calibration experiment metrics to %s", e2_file)

    return summary


if __name__ == "__main__":
    from asg.utils.config import get_repo_root

    root = get_repo_root()
    run_experiment_e2(root / "results" / "E2")
