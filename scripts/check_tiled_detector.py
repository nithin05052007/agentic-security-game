"""Compare full-frame and tiled inference on validation only, without retraining."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from asg.data.splits import load_split_image_paths
    from asg.perception.coco_metrics import evaluate_coco
    from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest

    weights = (
        ROOT
        / "results/detector_recovery_capacity_training/20261026T141203832810Z/fit/weights/best.pt"
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "results/tiled-validation" / stamp
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "weights": weights.relative_to(ROOT).as_posix(),
        "split": "val",
        "seed": 17,
        "imgsz": 960,
        "confidence": 0.001,
        "merge_iou": 0.6,
        "tile_side_fraction": 0.65,
        "include_full_frame": True,
        "max_minutes": 12,
        "test_data_used": False,
    }
    (output / "config.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    snapshot = source_manifest(ROOT)
    save_source_snapshot(ROOT, output, snapshot)
    (output / "env.txt").write_text(
        f"Python {sys.version}\nTorch {torch.__version__}\nCUDA {torch.version.cuda}\n",
        encoding="utf-8",
    )
    (output / "git_sha.txt").write_text("unavailable: human deferred Git\n", encoding="utf-8")
    state = {
        "status": "running",
        "seed": 17,
        "config": config,
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "source_hash": source_hash(snapshot),
        "weights_hash": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "completed_images": 0,
        "git_sha": None,
    }

    def write() -> None:
        (output / "metrics.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    write()
    begun = time.monotonic()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for this bounded validation diagnostic")
        model = YOLO(str(weights))
        assert list(model.names.values()) == ["dog", "elephant", "giraffe", "human", "lion"]
        paths = load_split_image_paths(ROOT, "val")
        gt = {"images": [], "annotations": [], "categories": [{"id": i + 1} for i in range(5)]}
        full, tiled = [], []
        input_hashes = {}
        seconds = {"full": 0.0, "tiled_total": 0.0}
        for index, path in enumerate(paths):
            if time.monotonic() - begun > config["max_minutes"] * 60:
                raise TimeoutError("Validation diagnostic budget reached")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable image {path}")
            height, width = image.shape[:2]
            gt["images"].append(
                {"id": index, "file_name": path.name, "width": width, "height": height}
            )
            label = path.parent.parent / "labels" / f"{path.stem}.txt"
            for line in label.read_text(encoding="utf-8").splitlines():
                cls, cx, cy, bw, bh = map(float, line.split())
                w, h = bw * width, bh * height
                gt["annotations"].append(
                    {
                        "id": len(gt["annotations"]) + 1,
                        "image_id": index,
                        "category_id": int(cls) + 1,
                        "bbox": [(cx - bw / 2) * width, (cy - bh / 2) * height, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    }
                )
            input_hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            input_hashes[label.relative_to(ROOT).as_posix()] = hashlib.sha256(
                label.read_bytes()
            ).hexdigest()
            started = time.monotonic()
            predictions = model.predict(
                image, imgsz=960, conf=0.001, iou=0.7, device="0", verbose=False, max_det=300
            )[0]
            seconds["full"] += time.monotonic() - started
            boxes = predictions.boxes.data.detach().cpu().numpy().copy()

            def records(values, image_id=index):
                return [
                    {
                        "image_id": image_id,
                        "category_id": int(row[5]) + 1,
                        "bbox": [
                            float(row[0]),
                            float(row[1]),
                            float(row[2] - row[0]),
                            float(row[3] - row[1]),
                        ],
                        "score": float(row[4]),
                    }
                    for row in values
                ]

            full.extend(records(boxes))
            started = time.monotonic()
            tw, th = round(width * 0.65), round(height * 0.65)
            origins = [(0, 0), (width - tw, 0), (0, height - th), (width - tw, height - th)]
            crops = [image[y : y + th, x : x + tw] for x, y in origins]
            batch = model.predict(
                crops, imgsz=960, conf=0.001, iou=0.7, device="0", verbose=False, max_det=300
            )
            combined = [boxes]
            for prediction, (x, y) in zip(batch, origins, strict=True):
                data = prediction.boxes.data.detach().cpu().numpy().copy()
                data[:, [0, 2]] += x
                data[:, [1, 3]] += y
                combined.append(data)
            data = np.concatenate(combined)
            if len(data):
                tensor = torch.from_numpy(data)
                keep = batched_nms(tensor[:, :4], tensor[:, 4], tensor[:, 5].long(), 0.6)[:300]
                data = data[keep.numpy()]
            tiled.extend(records(data))
            seconds["tiled_total"] += time.monotonic() - started
            state["completed_images"] = index + 1
            if (index + 1) % 25 == 0:
                write()
                print(f"validation {index + 1}/{len(paths)}", flush=True)
        state["full_frame"] = evaluate_coco(gt, full)
        state["tiled"] = evaluate_coco(gt, tiled)
        state["timing_seconds"] = seconds
        state["scope"] = (
            "Validation-only comparison under the same COCO evaluator. Tiled timing is extra crop and merge time, excluding shared full-frame inference. No test accuracy claim."
        )
        for relative, expected in input_hashes.items():
            if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
                raise RuntimeError("Validation inputs changed")
        if source_hash(source_manifest(ROOT)) != state["source_hash"]:
            raise RuntimeError("Source/configuration changed during validation")
        (output / "input_hashes.json").write_text(
            json.dumps(input_hashes, indent=2), encoding="utf-8"
        )
        (output / "coco_inputs.json").write_text(
            json.dumps({"ground_truth": gt, "full_frame": full, "tiled": tiled}), encoding="utf-8"
        )
        state["status"] = "completed"
        write()
        print(
            json.dumps(
                {
                    "run": str(output),
                    "full_frame": state["full_frame"]["mAP50"],
                    "tiled": state["tiled"]["mAP50"],
                },
                indent=2,
            )
        )
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        write()
        raise


if __name__ == "__main__":
    main()
