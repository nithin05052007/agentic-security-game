"""Export PPT-ready evidence from an existing detector evaluation, without fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(folder / f"{name}.pdf", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="results/E1/20261025T155814984129Z")
    parser.add_argument("--display-confidence", type=float, default=0.25)
    args = parser.parse_args()
    run = (ROOT / args.run).resolve()
    if not run.is_relative_to(ROOT / "results"):
        parser.error("Evaluation must be inside project results")
    measured = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if measured["status"] != "completed":
        parser.error("Evaluation must be completed")
    e = measured["evaluation"]
    evaluation_config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["config"]
    training_config = yaml.safe_load(
        (ROOT / evaluation_config["training_run"] / "config.yaml").read_text(encoding="utf-8")
    )["requested_config"]
    initial_name = Path(training_config["model_weights"]).name.lower()
    model_label = (
        "YOLO26s"
        if "yolo26s" in initial_name
        else "YOLO26n"
        if "yolo26n" in initial_name or "yolo26n" in training_config["model_weights"]
        else "YOLO detector"
    )
    if not e["conf_threshold"] <= args.display_confidence <= 1:
        parser.error("Display confidence cannot be below the cached evaluation threshold")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "results/yolo-presentation" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    ink, green, orange = "#153f34", "#007f73", "#c27c24"
    metric = e["metrics"]
    config = {
        "evaluation": run.relative_to(ROOT).as_posix(),
        "display_confidence": args.display_confidence,
        "example_selection": "First and middle filename-sorted held-out frames from every test sequence",
        "evaluation_metrics_sha256": digest(run / "metrics.json"),
        "cached_predictions_sha256": digest(run / "evaluation/coco_inputs.json"),
    }
    (folder / "config.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16, 9), facecolor="#f4f8f5")
    fig.text(
        0.06,
        0.90,
        f"{model_label} thermal detection results",
        fontsize=30,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.06,
        0.84,
        f"Selected model: seed {measured['seed']}   /   input {e['imgsz']}   /   held-out test split",
        color=ink,
        fontsize=17,
    )
    names = [
        ("mAP@0.50", "mAP50"),
        ("mAP@0.50:0.95", "mAP50_95"),
        ("Precision", "precision"),
        ("Recall", "recall"),
    ]
    for x, (label, key) in zip([0.06, 0.29, 0.52, 0.75], names, strict=True):
        fig.text(x, 0.62, f"{metric[key] * 100:.2f}%", fontsize=40, color=green, weight="bold")
        fig.text(x, 0.56, label, fontsize=19, color=ink)
    inputs = json.loads((run / "evaluation/coco_inputs.json").read_text(encoding="utf-8"))
    images = inputs["ground_truth"]["images"]
    annotations = inputs["ground_truth"]["annotations"]
    fig.text(
        0.06,
        0.41,
        f"{len(images)} test images     {len(annotations)} annotated objects     F1: {metric['f1_score'] * 100:.2f}%",
        fontsize=22,
        color=ink,
    )
    fig.text(
        0.06,
        0.31,
        "Measured performance is weak. Small thermal targets and human detections remain difficult.",
        fontsize=17,
        color="#a14b31",
    )
    fig.text(
        0.06,
        0.22,
        "Object detection requires both the correct class and a sufficiently overlapping bounding box.",
        fontsize=16,
        color=ink,
    )
    fig.text(
        0.06,
        0.15,
        "Precision/recall use the saved SDK summary. Confidence is not dataset accuracy.",
        fontsize=15,
        color=ink,
    )
    fig.text(
        0.06,
        0.07,
        f"Source: {config['evaluation']}/metrics.json  |  Single selected checkpoint, not three-seed mean",
        fontsize=10,
        color="#64766b",
    )
    save(fig, folder, "01_metrics")

    class_names = e["confusion_matrix"]["class_names"]
    supported = [name for name in class_names[:-1] if e["per_class_ground_truth_count"][name] > 0]
    fig, ax = plt.subplots(figsize=(13, 7))
    y = np.arange(len(supported))
    ap50 = [100 * e["per_class_AP50"][name] for name in supported]
    ap95 = [100 * e["per_class_AP50_95"][name] for name in supported]
    ax.barh(y - 0.18, ap50, 0.34, label="AP@0.50", color=green)
    ax.barh(y + 0.18, ap95, 0.34, label="AP@0.50:0.95", color=orange)
    for shift, values in [(-0.18, ap50), (0.18, ap95)]:
        for i, value in enumerate(values):
            ax.text(value + 0.3, i + shift, f"{value:.2f}%", va="center", fontsize=12)
    ax.set_yticks(
        y, [f"{name.title()}  (n={e['per_class_ground_truth_count'][name]})" for name in supported]
    )
    ax.invert_yaxis()
    ax.set_xlim(0, max(ap50) * 1.25)
    ax.set_xlabel("Average precision (%)")
    ax.set_title("Per-class detection results", fontsize=25, loc="left", pad=24)
    ax.legend(loc="lower right")
    fig.text(
        0.03,
        0.03,
        "Dog and lion have no test annotations. Their AP is unavailable, not zero. Selected seed 17.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, folder, "02_class_ap")

    cm = np.asarray(e["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(11, 9))
    chart = ax.imshow(cm + 1, cmap="Blues", norm=LogNorm(vmin=1, vmax=max(2, cm.max() + 1)))
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                fontsize=13,
                color="white" if cm[i, j] > 500 else ink,
            )
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("True class")
    ax.set_ylabel("Predicted class")
    ax.set_title("Detection confusion matrix", fontsize=24, pad=20)
    fig.colorbar(chart, ax=ax, shrink=0.75, label="Count + 1 (log colour scale)")
    fig.text(
        0.04,
        0.06,
        "Background column: unmatched predictions. Background row: missed annotations.",
        fontsize=12,
    )
    fig.text(
        0.04,
        0.025,
        "Saved SDK counts at confidence 0.001 and matching IoU 0.45. This differs from the 0.25 display examples.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, folder, "03_confusion")
    shutil.copyfile(run / "evaluation/BoxPR_curve.png", folder / "04_precision_recall.png")

    gt, pred, sequences = defaultdict(list), defaultdict(list), defaultdict(list)
    categories = {
        item["id"]: class_names[item["id"] - 1] for item in inputs["ground_truth"]["categories"]
    }
    if set(categories) != set(range(1, len(class_names))):
        raise ValueError("Saved COCO class IDs do not match the recorded detector mapping")
    for item in annotations:
        gt[item["image_id"]].append(item)
    for item in inputs["predictions"]:
        if item["score"] >= args.display_confidence:
            pred[item["image_id"]].append(item)
    for item in images:
        sequences[item["file_name"].split("_")[0]].append(item)
    records = []
    for sequence in sorted(sequences):
        ordered = sorted(sequences[sequence], key=lambda item: item["file_name"])
        for offset in [0, len(ordered) // 2]:
            item = ordered[offset]
            path = run / "dataset/test/images" / item["file_name"]
            if not path.is_file():
                raise FileNotFoundError(path)
            image = np.asarray(Image.open(path).convert("RGB"))
            fig, axes = plt.subplots(1, 2, figsize=(16, 6.3), facecolor="white")
            for ax, boxes, title, colour in [
                (axes[0], gt[item["id"]], "Ground-truth annotations", green),
                (axes[1], pred[item["id"]], "Saved YOLO predictions", "#c65532"),
            ]:
                ax.imshow(image)
                ax.set_xlim(0, image.shape[1])
                ax.set_ylim(image.shape[0], 0)
                for box in boxes:
                    x, y0, w, h = box["bbox"]
                    ax.add_patch(
                        Rectangle((x, y0), w, h, fill=False, edgecolor=colour, linewidth=1.8)
                    )
                    label = categories[box["category_id"]]
                    if "score" in box:
                        label += f" {box['score']:.2f}"
                    ax.text(
                        x,
                        max(9, y0 - 3),
                        label,
                        color="white",
                        fontsize=9,
                        bbox={"facecolor": colour, "alpha": 0.9, "pad": 1.2, "edgecolor": "none"},
                    )
                ax.set_title(f"{title} ({len(boxes)})", fontsize=17)
                ax.axis("off")
            name = f"example_{sequence}_{offset:03d}"
            fig.suptitle(f"Held-out thermal frame: {item['file_name']}", fontsize=16, y=0.98)
            fig.text(
                0.03,
                0.045,
                f"Cached evaluation predictions, confidence >= {args.display_confidence:.2f}, NMS IoU {e['nms_iou_threshold']}. Labels are dataset annotations.",
                fontsize=12,
            )
            fig.text(
                0.03,
                0.01,
                "Fixed examples from every test sequence. Wrong classes, false alarms and missed objects remain visible.",
                fontsize=12,
            )
            fig.tight_layout(rect=(0, 0.08, 1, 0.94))
            save(fig, folder, name)
            records.append(
                {
                    "figure": name + ".png",
                    "frame": item["file_name"],
                    "image_sha256": digest(path),
                    "ground_truth": gt[item["id"]],
                    "predictions": pred[item["id"]],
                }
            )

    report = [
        "# YOLO results for presentation",
        "",
        "## Selected model: seed 17",
        "",
        "These figures export the recorded held-out evaluation. This export does not retrain or rerun inference.",
        "The earlier 7.47% AP50 and 3.02% AP50:95 figures were three-seed means. This report shows the actual selected seed-17 checkpoint.",
        "",
        "| Metric | Selected checkpoint |",
        "|---|---:|",
    ]
    report.extend(f"| {name} | {value * 100:.2f}% |" for name, value in metric.items())
    report += [
        "",
        "![Metrics](01_metrics.png)",
        "![Class AP](02_class_ap.png)",
        "![Confusion](03_confusion.png)",
        "![PR curve](04_precision_recall.png)",
        "",
        "## What the prediction looks like",
        "",
        "Green boxes are ground truth. Orange boxes are cached detector predictions at confidence 0.25. A high confidence can still be wrong.",
        "Examples use the first and middle filename-sorted frame in each held-out sequence, without selecting for success.",
        "",
    ]
    report.extend(f"![{record['frame']}]({record['figure']})" for record in records)
    report += [
        "",
        "## Interpretation",
        "",
        "Performance is poor, especially for humans and giraffes. The results do not support a reliable poacher detector. Human is a dataset class, not a poacher identity.",
        "mAP is an object-detection measure and is not directly comparable to your friend's image-classification accuracy.",
        "The confusion matrix includes a background row/column and uses confidence 0.001, matching IoU 0.45. Visualization examples use confidence 0.25. Neither threshold changes the logged AP summary.",
        "F1 is the harmonic mean of SDK mean precision and mean recall, not mean class F1. Dog and lion AP lack held-out support.",
        "The test images come from four sequences. Results are descriptive for this split, not a statistical claim about new forests.",
        "",
        f"Source: `{config['evaluation']}/metrics.json`. Seed: {measured['seed']}. Git: unavailable (human deferred Git). Original source hash: `{measured['source_hash']}`.",
    ]
    (folder / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = source_manifest(ROOT)
    save_source_snapshot(ROOT, folder, manifest)
    (folder / "git_sha.txt").write_text("unavailable: Git deferred by human\n", encoding="utf-8")
    shutil.copyfile(run / "env.txt", folder / "evaluation_env.txt")
    (folder / "env.txt").write_text(
        f"Python: {sys.version}\nmatplotlib: {matplotlib.__version__}\nnumpy: {np.__version__}\n",
        encoding="utf-8",
    )
    result = {
        "status": "completed",
        "seed": measured["seed"],
        "config": config,
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "source_hash": source_hash(manifest),
        "git_sha": None,
        "metrics": metric,
        "images": len(images),
        "ground_truth_objects": len(annotations),
        "examples": records,
        "artifacts": {
            path.name: digest(path) for path in folder.iterdir() if path.suffix in {".png", ".pdf"}
        },
    }
    (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(folder)


if __name__ == "__main__":
    main()
