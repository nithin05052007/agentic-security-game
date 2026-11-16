"""Check CUDA tensor operations and torchvision NMS without training or downloads."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision


def check_cuda(output_dir: Path, weights: Path | None = None) -> bool:
    """Save an environment smoke-check record; this is not a performance benchmark.

    Args:
        output_dir: Local directory for cuda-check.json.
        weights: Optional existing detector checkpoint for a zero-image GPU smoke check.

    Returns:
        Whether both deterministic CUDA computations matched their expected values.
    """
    report: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Environment smoke check only; no training or accuracy measurement",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": None,
        "total_memory_bytes": None,
        "compute_capability": None,
        "tensor_check_passed": False,
        "torchvision_nms_passed": False,
        "detector_inference_passed": None,
    }
    try:
        if not report["cuda_available"]:
            raise RuntimeError("CUDA is unavailable in this Python environment")
        device = torch.cuda.get_device_properties(0)
        report["device_name"] = device.name
        report["total_memory_bytes"] = device.total_memory
        report["compute_capability"] = [device.major, device.minor]
        cpu_input = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        gpu_input = cpu_input.to("cuda:0")
        actual = (gpu_input @ gpu_input.T).cpu()
        expected = cpu_input @ cpu_input.T
        report["tensor_check_passed"] = bool(torch.equal(actual, expected))
        boxes = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=torch.float32, device="cuda:0")
        scores = torch.tensor([0.9, 0.5], device="cuda:0")
        kept = torchvision.ops.nms(boxes, scores, 0.5).cpu().tolist()
        report["torchvision_nms_passed"] = kept == [0]
        if weights is not None:
            if not weights.is_file():
                raise FileNotFoundError(f"Local detector checkpoint not found: {weights}")
            import hashlib

            import numpy as np
            from ultralytics import YOLO  # type: ignore[attr-defined]

            model = YOLO(str(weights))
            predictions = model.predict(
                np.zeros((640, 640, 3), dtype=np.uint8),
                device=0,
                verbose=False,
                save=False,
                augment=False,
            )
            predictor_device = model.predictor.device
            report["detector_inference_passed"] = predictor_device.type == "cuda"
            report["detector_predictor_device"] = str(predictor_device)
            report["detector_wrapper_device"] = str(model.device)
            boxes = predictions[0].boxes
            report["detector_output_device"] = str(boxes.data.device) if boxes is not None else None
            report["detector_weights_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
            report["detector_input"] = "All-zero uint8 image, 640x640; no accuracy evaluation"
        torch.cuda.synchronize()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    passed = bool(
        report["tensor_check_passed"]
        and report["torchvision_nms_passed"]
        and report["detector_inference_passed"] is not False
        and "error" not in report
    )
    report["passed"] = passed
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "cuda-check.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/verification/cuda"))
    parser.add_argument("--weights", type=Path, help="Existing local checkpoint; never downloaded")
    args = parser.parse_args()
    raise SystemExit(0 if check_cuda(args.output_dir, args.weights) else 1)
