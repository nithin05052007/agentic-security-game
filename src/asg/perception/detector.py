"""Perception detector evaluation and benchmarking module (Experiment E1).

Reference:
    SPEC.md §4: "Report on the held-out test split: mAP@0.5, mAP@0.5:0.95,
    per-class AP, AP by object size, precision-recall curves, confusion matrix,
    inference latency. Report separately for real vs synthetic sequences."
"""

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ultralytics import YOLO  # type: ignore[attr-defined]

from asg.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_detector(
    weights_path: Path,
    data_yaml_path: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str = "cpu",
    conf: float = 0.15,
    iou: float = 0.5,
    *,
    output_dir: Path | None = None,
    options: Mapping[str, Any] | None = None,
    on_batch_end: Callable[[Any], None] | None = None,
    expected_names: list[str] | None = None,
    coco_metrics: bool = False,
) -> dict[str, Any]:
    """Run comprehensive detector evaluation on a dataset split.

    Args:
        weights_path: Path to PyTorch model weights (.pt).
        data_yaml_path: Path to YOLO data configuration YAML.
        split: Dataset split ('val' or 'test').
        imgsz: Input resolution.
        device: Computation device ('cpu' or 'cuda:0').
        conf: Confidence threshold.
        iou: NMS IoU threshold.
        output_dir: Optional isolated SDK output directory.
        options: Extra SDK settings supplied by the provenance-checked runner.
        on_batch_end: Optional cooperative evaluation deadline callback.
        expected_names: Required class order, when evaluating a known dataset.
        coco_metrics: Also compute native-pixel area AP and save COCO input boxes.

    Returns:
        Dictionary containing overall and per-class metrics, latency, and metadata.
    """
    logger.info("Loading model weights from %s", weights_path)
    model = YOLO(str(weights_path))
    if expected_names is not None and list(model.names.values()) != expected_names:
        raise ValueError("Checkpoint class order differs from the dataset class order")
    if on_batch_end is not None:
        model.add_callback("on_val_batch_end", on_batch_end)
    sdk_options = dict(options or {})
    protected = {"data", "split", "imgsz", "device", "conf", "iou", "project", "name"}
    if protected & sdk_options.keys():
        raise ValueError("Extra evaluation options cannot override explicit settings")
    if output_dir is not None:
        sdk_options.update(project=str(output_dir.parent), name=output_dir.name, exist_ok=False)
    coco_inputs: dict[str, Any] = {}
    if coco_metrics:
        sdk_options["save_json"] = True

        def capture_coco(validator: Any) -> None:
            # Capture the installed SDK's original-pixel GT/prediction boxes before
            # its optional external evaluator; never allow an implicit package install.
            import copy

            if not validator.gdict:
                raise ValueError("This workflow requires a custom YOLO dataset for COCO export")
            ground_truth = copy.deepcopy(validator.gdict)
            detections = iter(validator.jdict)
            predictions: list[dict[str, Any]] = []
            for image, count, file in zip(
                ground_truth["images"],
                validator.pred_counts,
                validator.dataloader.dataset.im_files,
                strict=True,
            ):
                image["file_name"] = Path(file).name
                predictions.extend(
                    {**next(detections), "image_id": image["id"]} for _ in range(count)
                )
            coco_inputs.update(ground_truth=ground_truth, predictions=predictions)
            validator.args.save_json = False

        model.add_callback("on_val_end", capture_coco)

    logger.info("Evaluating on split '%s' using %s (imgsz=%d)...", split, data_yaml_path, imgsz)
    metrics = model.val(
        data=str(data_yaml_path),
        split=split,
        imgsz=imgsz,
        device=device,
        conf=conf,
        iou=iou,
        verbose=False,
        **sdk_options,
    )

    names = model.names
    num_classes = len(names)

    # Extract mAP values
    measured = len(metrics.box.ap_class_index) > 0

    def finite(value: Any, digits: int = 4) -> float | None:
        number = float(value)
        return round(number, digits) if math.isfinite(number) else None

    map50 = finite(metrics.box.map50) if measured else None
    map50_95 = finite(metrics.box.map) if measured else None
    mp = finite(metrics.box.mp) if measured else None
    mr = finite(metrics.box.mr) if measured else None

    # Ultralytics box.maps is AP averaged over IoU thresholds and fills missing
    # classes with the overall mean. Use measured AP rows and their class IDs.
    per_class_ap50: dict[str, float | None] = dict.fromkeys(names.values())
    per_class_ap50_95: dict[str, float | None] = dict.fromkeys(names.values())
    for row, class_id in enumerate(metrics.box.ap_class_index):
        name = names[int(class_id)]
        per_class_ap50[name] = finite(metrics.box.ap50[row])
        per_class_ap50_95[name] = finite(metrics.box.ap[row])
    supports = getattr(metrics, "nt_per_class", None)
    per_class_counts = {
        name: int(supports[class_id]) if supports is not None else None
        for class_id, name in names.items()
    }

    # Speed metrics
    speed = metrics.speed
    stages = [speed.get(name) for name in ("preprocess", "inference", "postprocess")]
    valid_speed = all(
        value is not None and math.isfinite(float(value)) and value >= 0 for value in stages
    )
    total_latency_ms = sum(map(float, stages)) if valid_speed else None
    fps = 1000.0 / total_latency_ms if total_latency_ms and total_latency_ms > 0 else None
    f1 = 2 * mp * mr / (mp + mr) if mp is not None and mr is not None and mp + mr > 0 else None
    if measured and mp == 0 and mr == 0:
        f1 = 0.0

    results = {
        "schema_version": "3.0",
        "model_path": str(weights_path),
        "split": split,
        "imgsz": imgsz,
        "device": device,
        "conf_threshold": conf,
        "nms_iou_threshold": iou,
        "num_classes": num_classes,
        "metrics": {
            "mAP50": map50,
            "mAP50_95": map50_95,
            "precision": mp,
            "recall": mr,
            "f1_score": finite(f1) if f1 is not None else None,
        },
        "f1_scope": "Harmonic mean of SDK mean precision and mean recall; not mean class F1",
        "metric_status": "measured" if measured else "no_measured_class_rows",
        "per_class_AP50": per_class_ap50,
        "per_class_AP50_95": per_class_ap50_95,
        "per_class_ground_truth_count": per_class_counts,
        "fps_scope": "Reciprocal per-image latency; not measured sustained throughput",
        "latency_ms": {
            **{
                name: finite(value, 2) if value is not None else None
                for name, value in zip(
                    ("preprocess", "inference", "postprocess"), stages, strict=True
                )
            },
            "total": finite(total_latency_ms, 2) if total_latency_ms is not None else None,
            "fps": finite(fps, 1) if fps is not None else None,
        },
    }

    # Raw arrays allow figures to be regenerated from saved measurements.
    curves = getattr(metrics, "curves_results", None)
    if isinstance(curves, list):
        results["curves"] = [
            {
                "x": x.tolist() if hasattr(x, "tolist") else x,
                "y": y.tolist() if hasattr(y, "tolist") else y,
                "x_label": x_label,
                "y_label": y_label,
            }
            for x, y, x_label, y_label in curves
        ]
        results["curve_class_ids"] = [int(index) for index in metrics.box.ap_class_index]
    matrix = getattr(metrics, "confusion_matrix", None)
    if matrix is not None and hasattr(matrix, "matrix") and output_dir is not None:
        # The SDK accumulates this only when plots=True.
        if sdk_options.get("plots") is True:
            results["confusion_matrix"] = {
                "matrix": matrix.matrix.tolist(),
                "orientation": "[predicted, true]",
                "class_names": list(names.values()) + ["background"],
                "confidence_threshold": conf,
                "matching_iou_threshold": 0.45,
                "threshold_scope": "Installed SDK confusion matching uses IoU 0.45; separate from AP and NMS",
            }
    if coco_metrics:
        from asg.data.sources import load_source_lookup
        from asg.perception.coco_metrics import evaluate_coco
        from asg.perception.training import _write_json

        if not coco_inputs:
            raise RuntimeError("SDK did not expose COCO evaluation inputs")
        results["coco"] = evaluate_coco(**coco_inputs)
        lookup = load_source_lookup()
        results["coco_by_source"] = {
            source: evaluate_coco(
                **coco_inputs,
                image_ids=[
                    image["id"]
                    for image in coco_inputs["ground_truth"]["images"]
                    if lookup.get(image["file_name"].split("_")[0], "unknown") == source
                ],
            )
            for source in ("real", "synthetic", "unknown")
        }
        results["source_classification_scope"] = (
            "Official annotation directory membership; unknown IDs are not inferred"
        )
        if output_dir is not None:
            _write_json(output_dir / "coco_inputs.json", coco_inputs)

    return results


if __name__ == "__main__":
    from asg.perception.evaluation import main

    main()
