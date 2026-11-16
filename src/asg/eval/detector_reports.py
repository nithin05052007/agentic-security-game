"""Single-fit E1 tables and figures from saved evaluation records (SPEC §§4, 10)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from asg.utils.provenance import verify_source_snapshot


def evaluation_records(results_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Select completed E1 records with matching config, seed and revision logs.

    Historical top-level benchmarks are intentionally excluded. These checks
    establish internal artifact consistency, not authenticity of a Git history.

    Args:
        results_dir: Parent of the E1 experiment folder.

    Returns:
        Valid timestamp directories and their saved measurements.
    """
    records = []
    for path in sorted((results_dir / "E1").glob("*/metrics.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "completed" or "evaluation" not in record:
            continue
        run = path.parent
        try:
            config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
            sha = (run / "git_sha.txt").read_text(encoding="utf-8").strip()
            if record.get("provenance_mode") == "source_snapshot":
                verify_source_snapshot(run, record["source_hash"])
                provenance_valid = (
                    record["source_hash"]
                    == config["source_hash"]
                    == config["logical_config"]["source_hash"]
                )
            else:
                provenance_valid = bool(
                    re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha)
                ) and sha == record.get("git_sha") == config.get("git_sha")
            logical_hash = hashlib.sha256(
                json.dumps(config["logical_config"], sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            valid = (
                provenance_valid
                and logical_hash == record.get("config_hash") == config.get("config_hash")
                and type(record.get("seed")) is int
                and record["seed"] == config["config"]["seed"]
                and (run / "env.txt").is_file()
                and record["evaluation"].get("schema_version") == "3.0"
            )
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
            valid = False
        if valid:
            records.append((run, record))
    return records


def generate_e1_tables(results_dir: Path) -> dict[str, str]:
    """Write per-fit E1 Markdown from logged values; missing values stay unmeasured.

    Args:
        results_dir: Parent of the E1 experiment folder.

    Returns:
        Generated file paths mapped to Markdown content.
    """
    tables = {}

    def value(number: Any) -> str:
        return "TODO: not yet measured" if number is None else str(number)

    for run, record in evaluation_records(results_dir):
        evaluation = record["evaluation"]
        rows = [
            "# E1 single-fit held-out evaluation",
            "",
            "Source: metrics.json; configuration: config.yaml; environment: env.txt.",
            "",
            "This is one fit. Between-seed confidence intervals and the E1 model comparison are not measured.",
            "",
            "| Metric | Logged value |",
            "|---|---|",
        ]
        for name, number in evaluation["metrics"].items():
            rows.append(f"| {name} | {value(number)} |")
        rows.extend(["", "| Class | Ground-truth objects | AP50 | AP50:95 |", "|---|---|---|---|"])
        for name, number in evaluation["per_class_AP50"].items():
            rows.append(
                f"| {name} | {value(evaluation['per_class_ground_truth_count'].get(name))} | "
                f"{value(number)} | {value(evaluation['per_class_AP50_95'].get(name))} |"
            )
        rows.extend(
            [
                "",
                "Latency (SDK milliseconds per image):",
                "",
                "| Stage | Logged milliseconds |",
                "|---|---|",
            ]
        )
        for stage in ("preprocess", "inference", "postprocess", "total"):
            rows.append(f"| {stage} | {value(evaluation['latency_ms'].get(stage))} |")
        rows.extend(
            [
                "",
                evaluation["fps_scope"],
                "",
                evaluation["f1_scope"],
                "",
                "Confidence/NMS thresholds: "
                f"{evaluation['conf_threshold']} / {evaluation['nms_iou_threshold']}.",
                "",
            ]
        )
        rows.extend(f"- TODO: not yet measured — {item}" for item in record.get("unmeasured", []))
        rows.extend(f"- Limitation: {item}" for item in record.get("limitations", []))
        if "coco" in evaluation:
            rows.extend(
                [
                    "",
                    "COCO area AP (native image pixels; max 100 detections):",
                    "",
                    "| Object area | AP50:95 |",
                    "|---|---|",
                ]
            )
            rows.extend(
                f"| {area} | {value(number)} |"
                for area, number in evaluation["coco"]["AP_by_area"].items()
            )
        if "coco_by_source" in evaluation:
            rows.extend(
                [
                    "",
                    "| Source | Images | Ground-truth objects | COCO AP50:95 |",
                    "|---|---|---|---|",
                ]
            )
            rows.extend(
                f"| {source} | {metrics['image_count']} | {metrics['ground_truth_count']} | {value(metrics['mAP50_95'])} |"
                for source, metrics in evaluation["coco_by_source"].items()
            )
        content = "\n".join(rows) + "\n"
        path = run / "table_detector.md"
        path.write_text(content, encoding="utf-8")
        tables[str(path)] = content
    return tables


def plot_e1_evaluations(results_dir: Path) -> None:
    """Write 300 DPI PNG and vector PDF curves/confusion from saved E1 arrays.

    Args:
        results_dir: Parent of the E1 experiment folder.
    """
    for run, record in evaluation_records(results_dir):
        evaluation = record["evaluation"]
        names = list(evaluation["per_class_AP50"])
        colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
        for index, curve in enumerate(evaluation.get("curves", [])):
            x, y = np.asarray(curve["x"]), np.asarray(curve["y"])
            ids = evaluation["curve_class_ids"]
            if x.ndim != 1 or y.shape != (len(ids), len(x)) or not len(ids):
                continue
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for row, class_id in enumerate(ids):
                ax.plot(x, y[row], color=colors[row % len(colors)], label=names[class_id])
            ax.set(
                xlabel=f"{curve['x_label']} (fraction)",
                ylabel=f"{curve['y_label']} (fraction)",
                xlim=(0, 1),
                ylim=(0, 1),
                title="E1 single fit; no between-seed CI",
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(run / f"curve_{index}.png", dpi=300)
            fig.savefig(run / f"curve_{index}.pdf")
            plt.close(fig)
        confusion = evaluation.get("confusion_matrix")
        if confusion is not None:
            fig, ax = plt.subplots(figsize=(7, 6))
            heatmap = ax.imshow(confusion["matrix"], cmap="Blues")
            labels = confusion["class_names"]
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            ax.set(
                xlabel="True class",
                ylabel="Predicted class",
                title="E1 single-fit confusion counts",
            )
            fig.colorbar(heatmap, ax=ax, label="Object count")
            fig.tight_layout()
            fig.savefig(run / "confusion.png", dpi=300)
            fig.savefig(run / "confusion.pdf")
            plt.close(fig)
