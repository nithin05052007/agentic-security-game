"""Optional real YOLO thermal replay coupled to the classroom DSA planner."""

from __future__ import annotations

import base64
import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from asg.semester.planner import validate_scenario


def detections_to_scenario(
    scenario: dict[str, Any],
    detections: list[dict[str, Any]],
    width: int,
    height: int,
    background_threat: float,
) -> dict[str, Any]:
    """Map box centres into an image grid with an explicit classroom baseline.

    Args:
        scenario: Base grid and user-drawn obstacles; old scores are replaced.
        detections: Actual model boxes, class names and raw confidence scores.
        width: Original image width in pixels.
        height: Original image height in pixels.
        background_threat: Assumed input score in cells with no human detection.

    Returns:
        Scores for a qualitative image-plane demonstration, not geolocation.
    """
    validate_scenario(scenario)
    if width <= 0 or height <= 0 or not 0 <= background_threat <= 1:
        raise ValueError("Invalid image dimensions or baseline threat")
    rows, cols = scenario["rows"], scenario["cols"]
    count = rows * cols
    result = {**scenario, "threat": [background_threat] * count, "animal_value": [1.0] * count}
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        col = min(cols - 1, max(0, int((x1 + x2) / 2 / width * cols)))
        row = min(rows - 1, max(0, int((y1 + y2) / 2 / height * rows)))
        cell = row * cols + col
        confidence = min(1.0, max(0.0, float(detection["confidence"])))
        if detection["class_name"] == "human":
            result["threat"][cell] = max(result["threat"][cell], confidence)
        else:
            result["animal_value"][cell] = max(result["animal_value"][cell], 1 + 9 * confidence)
    result["scope"] = (
        "Real YOLO detections mapped to an image-grid DSA illustration; raw scores and assumed baseline are not calibrated probabilities"
    )
    result["mapping"] = {
        "method": "box centre / frame dimensions",
        "background_threat": background_threat,
        "animal_value": "1 + 9 * highest animal confidence in cell",
        "obstacles": "manually drawn classroom obstacles, not detected terrain",
    }
    return result


class ThermalReplay:
    """Lazy, serialized inference over local held-out thermal frames.

    Only the optional live launcher imports detector dependencies. Normal course
    planning remains usable with the Python standard library.
    """

    def __init__(self, root: Path) -> None:
        from asg.data.splits import load_split_image_paths
        from asg.perception.training import _hash_file

        self.root = root
        self.config = json.loads((root / "configs/semester_live.json").read_text(encoding="utf-8"))
        selection = json.loads((root / self.config["selection"]).read_text(encoding="utf-8"))
        self.weights = Path(selection["representative_checkpoint"]).resolve()
        if (
            not self.weights.is_relative_to(root / "results/E1_training")
            or not self.weights.is_file()
        ):
            raise ValueError("The local trained YOLO checkpoint is missing")
        recorded = json.loads(
            (self.weights.parents[2] / "metrics.json").read_text(encoding="utf-8")
        )
        self.weights_hash = _hash_file(self.weights)
        if self.weights_hash != recorded["best_checkpoint_sha256"]:
            raise ValueError("Trained YOLO checkpoint hash does not match its saved run")
        self.sequences: dict[str, list[Path]] = defaultdict(list)
        for path in load_split_image_paths(root, "test"):
            self.sequences[path.name.split("_")[0]].append(path)
        for paths in self.sequences.values():
            paths.sort()
        if not self.sequences:
            raise ValueError("No local thermal replay frames are available")
        self.lock = threading.Lock()
        self.model: Any = None

    def info(self) -> dict[str, Any]:
        """Return source availability and explicit replay limitations."""
        return {
            "available": True,
            "sequences": {key: len(paths) for key, paths in self.sequences.items()},
            "default_sequence": self.config["default_sequence"],
            "confidence": self.config["confidence"],
            "weights": self.weights.relative_to(self.root).as_posix(),
            "scope": "Sampled recorded thermal frames, processed on demand; not a live camera or original video frame rate",
        }

    def frame(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run actual YOLO inference and draw its boxes plus the resulting paths.

        Args:
            request: Sequence ID, frame index, confidence and grid scenario.

        Returns:
            Annotated JPEG, actual detections, updated grid and computed plan.
        """
        import cv2
        import torch
        from ultralytics import YOLO  # type: ignore[attr-defined]

        from asg.perception.training import _hash_file
        from asg.semester.server import run_and_save

        sequence = request.get("sequence", self.config["default_sequence"])
        if sequence not in self.sequences:
            raise ValueError("Choose an available local thermal sequence")
        index = request.get("index", 0)
        if type(index) is not int or not 0 <= index < len(self.sequences[sequence]):
            raise ValueError("Frame index is outside the sequence")
        confidence = request.get("confidence", self.config["confidence"])
        if type(confidence) not in (int, float) or not 0.01 <= confidence <= 0.95:
            raise ValueError("Confidence threshold must be 0.01–0.95")
        validate_scenario(request["scenario"])
        path = self.sequences[sequence][index]
        with self.lock:
            if self.model is None:
                self.model = YOLO(str(self.weights))
                if list(self.model.names.values()) != [
                    "dog",
                    "elephant",
                    "giraffe",
                    "human",
                    "lion",
                ]:
                    raise ValueError("Unexpected detector class mapping")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Local thermal frame could not be read")
            device = "0" if torch.cuda.is_available() else "cpu"
            started = time.perf_counter()
            prediction = self.model.predict(
                image,
                conf=confidence,
                iou=self.config["iou"],
                imgsz=self.config["imgsz"],
                device=device,
                max_det=300,
                verbose=False,
            )[0]
            inference_ms = (time.perf_counter() - started) * 1000
            detections = [
                {
                    "box": box,
                    "class_name": self.model.names[int(class_id)],
                    "confidence": float(score),
                }
                for box, class_id, score in zip(
                    prediction.boxes.xyxy.cpu().tolist(),
                    prediction.boxes.cls.cpu().tolist(),
                    prediction.boxes.conf.cpu().tolist(),
                    strict=True,
                )
            ]
            height, width = image.shape[:2]
            scenario = detections_to_scenario(
                request["scenario"], detections, width, height, self.config["background_threat"]
            )
            scenario["source_frame"] = {
                "path": path.relative_to(self.root).as_posix(),
                "sha256": _hash_file(path),
                "weights_sha256": self.weights_hash,
                "confidence_threshold": confidence,
                "detections": detections,
            }
            plan = run_and_save(self.root, scenario)
            annotated = prediction.plot()
            # Image-plane route overlay: these coordinates are not GPS/flight paths.
            colors = [(178, 114, 0), (167, 121, 204), (0, 94, 213), (115, 158, 0)]
            for unit, color in zip(plan["units"], colors, strict=False):
                points = [
                    (
                        int((cell % scenario["cols"] + 0.5) * width / scenario["cols"]),
                        int((cell // scenario["cols"] + 0.5) * height / scenario["rows"]),
                    )
                    for cell in unit["route"]
                ]
                for first, second in zip(points, points[1:], strict=False):
                    cv2.line(annotated, first, second, color, 2)
                if points:
                    cv2.circle(annotated, points[-1], 5, color, -1)
            success, jpeg = cv2.imencode(".jpg", annotated)
            if not success:
                raise ValueError("Could not encode detector output")
            return {
                "sequence": sequence,
                "index": index,
                "frames": len(self.sequences[sequence]),
                "image": "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode(),
                "detections": detections,
                "scenario": scenario,
                "plan": plan,
                "inference_ms": inference_ms,
                "device": device,
                "scope": self.info()["scope"],
            }
