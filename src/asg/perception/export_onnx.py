"""Export YOLO26n detector to standard ONNX format and verify numerical parity.

Reference: SPEC §10, TASKS Phase 7.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO  # type: ignore[attr-defined]

from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger

logger = get_logger(__name__)


def export_and_verify_onnx(
    output_dir: Path | None = None,
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Export fine-tuned YOLO26n weights to ONNX and verify numerical accuracy parity.

    Args:
        output_dir: Destination directory for ONNX model.
        tolerance: Maximum acceptable absolute difference between PyTorch and ONNX outputs.

    Returns:
        Dictionary containing export metadata and parity verification metrics.
    """
    root = get_repo_root()
    weights_path = root / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt"

    if output_dir is None:
        output_dir = root / "runs" / "detect" / "yolo26_birdsai" / "weights"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not weights_path.exists():
        raise FileNotFoundError(f"PyTorch weights not found at {weights_path}")

    logger.info("Loading PyTorch YOLO26n model from %s...", weights_path)
    model = YOLO(str(weights_path))

    # Export to ONNX format
    logger.info("Exporting model to ONNX (imgsz=640)...")
    onnx_file_str = model.export(format="onnx", imgsz=640, dynamic=False, simplify=True)
    onnx_path = Path(onnx_file_str)

    # Verify ONNX model structure
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model structure validated successfully.")

    # Create dummy input: 1 x 3 x 640 x 640
    dummy_input = np.random.uniform(0.0, 1.0, size=(1, 3, 640, 640)).astype(np.float32)

    # PyTorch Inference
    torch_tensor = torch.from_numpy(dummy_input)
    with torch.no_grad():
        pt_model: Any = model.model
        pt_model.eval()
        pt_out = pt_model(torch_tensor)[0].cpu().numpy()

    # ONNX Runtime Inference
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: dummy_input})[0]

    # Compute numerical parity difference
    abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    passed = bool(abs_diff <= tolerance)

    logger.info(
        "ONNX Parity Check: Max Abs Diff = %.6f, Mean Abs Diff = %.6f (Passed: %s)",
        abs_diff,
        mean_diff,
        passed,
    )

    result = {
        "model_name": "yolo26n_birdsai",
        "onnx_path": str(onnx_path),
        "onnx_file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "max_absolute_difference": round(abs_diff, 7),
        "mean_absolute_difference": round(mean_diff, 7),
        "tolerance": tolerance,
        "parity_verified": passed,
    }

    # Save verification record
    record_file = output_dir / "onnx_verification.json"
    with open(record_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    export_and_verify_onnx()
