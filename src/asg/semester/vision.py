"""Optional local inference for browser webcam, uploaded videos and images."""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from typing import Any


class VisionInputs:
    """Run browser-provided frames locally without saving camera images.

    The ordinary-camera model is the existing COCO checkpoint. A real detected
    person is labelled person, never inferred to be a poacher.
    """

    def __init__(self, root: Path, replay: Any = None) -> None:
        self.root = root
        self.replay = replay
        self.lock = replay.lock if replay is not None else threading.Lock()
        self.models: dict[str, Any] = {}
        self.camera: Any = None
        self.camera_lock = threading.Lock()
        s_coco = root / "data" / "weights" / "initial" / "yolo26s.pt"
        self.weights = {
            "coco": s_coco if s_coco.is_file() else (root / "data/weights/initial/yolo26n.pt")
        }
        thermal_pt = root / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best_thermal.pt"
        if not thermal_pt.is_file():
            thermal_pt = (
                replay.weights
                if replay is not None and getattr(replay, "weights", None)
                else (root / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt")
            )
        if thermal_pt and Path(thermal_pt).is_file():
            self.weights["thermal"] = Path(thermal_pt)

    def info(self) -> dict[str, Any]:
        """List only existing local checkpoints; no automatic downloads."""
        return {
            "models": [
                {
                    "id": key,
                    "label": "Everyday camera · YOLO26n COCO"
                    if key == "coco"
                    else "Thermal wildlife · fine-tuned YOLO26n",
                    "available": path.is_file(),
                }
                for key, path in self.weights.items()
            ],
            "privacy": "Frames are processed on localhost in memory. Camera images are not saved.",
            "person_label": "A detected person is not automatically a poacher.",
        }

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Infer one explicit browser image; never persist personal image bytes.

        Args:
            request: Bounded data URL, model ID and confidence threshold.

        Returns:
            Actual annotated model output and measured local inference time.
        """
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO  # type: ignore[attr-defined]

        model_id = request.get("model", "coco")
        if model_id not in self.weights or not self.weights[model_id].is_file():
            raise ValueError("Choose an available local model; no weights will be downloaded")
        encoded = request.get("image")
        if (
            not isinstance(encoded, str)
            or len(encoded) > 4000000
            or not encoded.startswith(("data:image/jpeg;base64,", "data:image/png;base64,"))
        ):
            raise ValueError("Send a JPEG/PNG preview frame smaller than 4 MB")
        try:
            binary = base64.b64decode(encoded.split(",", 1)[1], validate=True)
        except ValueError as exc:
            raise ValueError("Invalid image data") from exc
        image = cv2.imdecode(np.frombuffer(binary, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] * image.shape[1] > 8000000:
            raise ValueError("Image is unreadable or too large; use a preview-sized frame")
        confidence = request.get("confidence", 0.25)
        if type(confidence) not in (int, float) or not 0.01 <= confidence <= 0.95:
            raise ValueError("Confidence must be between 0.01 and 0.95")
        with self.lock:
            if model_id not in self.models:
                self.models[model_id] = YOLO(str(self.weights[model_id]))
            model = self.models[model_id]
            device = "0" if torch.cuda.is_available() else "cpu"
            started = time.perf_counter()
            prediction = model.predict(
                image,
                conf=confidence,
                iou=0.5,
                imgsz=960 if model_id == "thermal" else 640,
                device=device,
                max_det=100,
                verbose=False,
            )[0]
            elapsed = (time.perf_counter() - started) * 1000
            detections = [
                {"class_name": model.names[int(class_id)], "confidence": float(score), "box": box}
                for box, class_id, score in zip(
                    prediction.boxes.xyxy.cpu().tolist(),
                    prediction.boxes.cls.cpu().tolist(),
                    prediction.boxes.conf.cpu().tolist(),
                    strict=True,
                )
            ]
            success, output = cv2.imencode(".jpg", prediction.plot())
            if not success:
                raise ValueError("Could not render detector output")
        return {
            "image": "data:image/jpeg;base64," + base64.b64encode(output.tobytes()).decode(),
            "detections": detections,
            "inference_ms": elapsed,
            "device": device,
            "model": model_id,
            "privacy": self.info()["privacy"],
            "scope": "Raw general-object detections; person is not a poacher label. No saved camera images.",
        }

    def start_camera(self) -> dict[str, Any]:
        """Open the laptop camera only after the user's explicit Start action."""
        import cv2

        with self.camera_lock:
            if self.camera is None:
                capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not capture.isOpened():
                    capture.release()
                    raise ValueError(
                        "Laptop camera is unavailable. Close other camera apps, check Windows camera privacy settings, or try Browser camera."
                    )
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.camera = capture
        return {"status": "camera_started", "privacy": self.info()["privacy"]}

    def stop_camera(self) -> dict[str, Any]:
        """Release the OS camera handle and stop capture."""
        with self.camera_lock:
            if self.camera is not None:
                self.camera.release()
                self.camera = None
        return {"status": "camera_stopped"}

    def camera_frame(self, request: dict[str, Any]) -> dict[str, Any]:
        """Read one explicitly started local-camera frame and infer in memory."""
        import cv2

        with self.camera_lock:
            if self.camera is None:
                raise ValueError("Press Start laptop camera first")
            success, image = self.camera.read()
        if not success:
            self.stop_camera()
            raise ValueError("Camera frame could not be read; capture was stopped")
        success, encoded = cv2.imencode(".jpg", image)
        if not success:
            raise ValueError("Could not encode camera preview")
        return self.infer(
            {
                **request,
                "image": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode(),
            }
        )
