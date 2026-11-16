"""Reduced E1 seed summary from verified saved measurements (SPEC §§4, 10)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from asg.eval.detector_reports import evaluation_records
from asg.eval.stats import compute_bootstrap_ci
from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest


def summarize_values(values: list[float | None], *, seed: int, samples: int) -> dict[str, Any]:
    """Summarize three training seeds; absent-class support remains null.

    Args:
        values: Three measured fractions or three unsupported values.
        seed: Reproducible bootstrap seed.
        samples: Number of percentile bootstrap resamples.

    Returns:
        Mean, sample deviation, range and exploratory seed-only interval.
    """
    if len(values) != 3:
        raise ValueError("Reduced E1 requires exactly three seeds")
    if all(value is None for value in values):
        return {"values": values, "mean": None, "sd": None, "ci95": None}
    if any(value is None or not np.isfinite(value) for value in values):
        raise ValueError("Cannot mix unsupported and measured seed values")
    numeric = [float(value) for value in values if value is not None]
    mean, low, high = compute_bootstrap_ci(numeric, num_bootstraps=samples, seed=seed)
    return {
        "values": numeric,
        "mean": mean,
        "sd": float(np.std(numeric, ddof=1)),
        "minimum": min(numeric),
        "maximum": max(numeric),
        "ci95": [low, high],
    }


def generate_reduced_summary(root: Path) -> Path | None:
    """Generate repeatable E1 summary, PNG and PDF only from saved evaluations.

    Implements the human-approved reduction of SPEC §4. Intervals resample three
    training seeds on one fixed test set; no population or superiority inference.

    Args:
        root: Project directory containing the approved report config.

    Returns:
        Summary directory, or None when the reduced evaluations are not ready.
    """
    config_path = root / "configs/phase1_report.yaml"
    if not config_path.is_file():
        return None
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ledger = (root / cfg["ledger"]).resolve()
    if not ledger.is_relative_to(root / "outputs/phase1-reduced"):
        raise ValueError("Report ledger must stay in outputs/phase1-reduced")
    if not ledger.is_file():
        return None
    state = json.loads(ledger.read_text(encoding="utf-8"))
    evaluations = state.get("evaluations", [])
    if len(evaluations) != 3:
        return None
    if sorted(record["seed"] for record in evaluations) != [17, 29, 43]:
        raise ValueError("Expected exactly the approved training seeds")
    verified = dict(evaluation_records(root / "results"))
    inputs = {}
    for record in evaluations:
        run = Path(record["run_dir"]).resolve()
        if verified.get(run) != record:
            raise ValueError("Reduced evaluation is not a verified saved E1 record")
        path = run / "metrics.json"
        inputs[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    snapshot = source_manifest(root)
    logical = {**cfg, "input_metrics": inputs, "source_hash": source_hash(snapshot)}
    digest = hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()
    output: Path = (root / cfg["output_root"]).resolve()
    if not output.is_relative_to(root / "results"):
        raise ValueError("Summary output must stay under results")
    summaries = {}
    for key in ("mAP50", "mAP50_95", "precision", "recall"):
        summaries[key] = summarize_values(
            [item["evaluation"]["metrics"][key] for item in evaluations],
            seed=cfg["bootstrap_seed"],
            samples=cfg["bootstrap_samples"],
        )
    for name in evaluations[0]["evaluation"]["per_class_AP50_95"]:
        summaries[f"{name}_AP50_95"] = summarize_values(
            [item["evaluation"]["per_class_AP50_95"][name] for item in evaluations],
            seed=cfg["bootstrap_seed"],
            samples=cfg["bootstrap_samples"],
        )
    for area in evaluations[0]["evaluation"]["coco"]["AP_by_area"]:
        summaries[f"COCO_{area}_AP50_95"] = summarize_values(
            [item["evaluation"]["coco"]["AP_by_area"][area] for item in evaluations],
            seed=cfg["bootstrap_seed"],
            samples=cfg["bootstrap_samples"],
        )
    result = {
        "status": "completed",
        "seed": cfg["bootstrap_seed"],
        "config_hash": digest,
        "git_sha": None,
        "provenance_mode": "source_snapshot",
        "source_hash": source_hash(snapshot),
        "training_seeds": [item["seed"] for item in evaluations],
        "scope": state["scope"],
        "omitted": state["omitted"],
        "interval_scope": "Exploratory 95% percentile bootstrap over three training seeds on one fixed test split; not video/population uncertainty or evidence of superiority",
        "metrics": summaries,
        "input_metrics": inputs,
    }
    matches = [
        path.parent
        for path in output.glob("*/metrics.json")
        if json.loads(path.read_text(encoding="utf-8")).get("config_hash") == digest
    ]
    run = (
        matches[0] if matches else output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    if not matches:
        run.mkdir(parents=True)
        (run / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (run / "config.yaml").write_text(yaml.safe_dump(logical), encoding="utf-8")
        (run / "git_sha.txt").write_text("UNAVAILABLE: Git deferred by human\n", encoding="utf-8")
        (run / "env.txt").write_bytes((Path(evaluations[0]["run_dir"]) / "env.txt").read_bytes())
        save_source_snapshot(root, run, snapshot)
    else:
        if json.loads((run / "metrics.json").read_text(encoding="utf-8")) != result:
            raise ValueError("Existing aggregate record changed")
    rows = [
        "# Reduced E1: YOLO26n / 640 pixels / three training seeds",
        "",
        state["scope"],
        "",
        result["interval_scope"],
        "",
        "All AP, precision and recall values are fractions.",
        "",
        "| Metric | Mean | Sample SD | Seed-only 95% interval |",
        "|---|---|---|---|",
    ]
    for key, stats in summaries.items():
        if stats["mean"] is None:
            rows.append(f"| {key} | unsupported | unsupported | unsupported |")
        else:
            low, high = stats["ci95"]
            rows.append(
                f"| {key} | {stats['mean']:.5f} | {stats['sd']:.5f} | [{low:.5f}, {high:.5f}] |"
            )
    rows.extend(
        [
            "",
            "SDK AP and COCO area AP use different integrations; compare only like metrics.",
            "",
            state["omitted"],
            "",
            "Input evaluation records:",
            "",
        ]
    )
    rows.extend(f"- `{path}` (SHA-256 `{digest_value}`)" for path, digest_value in inputs.items())
    (run / "table_seed_summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    keys = ["mAP50_95", "elephant_AP50_95", "giraffe_AP50_95", "human_AP50_95"]
    means = np.array([summaries[key]["mean"] for key in keys])
    intervals = np.array([summaries[key]["ci95"] for key in keys])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(keys)), means, color=["#0072B2", "#E69F00", "#009E73", "#CC79A7"])
    ax.errorbar(
        range(len(keys)),
        means,
        yerr=np.stack((means - intervals[:, 0], intervals[:, 1] - means)),
        fmt="none",
        ecolor="black",
        capsize=5,
    )
    ax.set_xticks(range(len(keys)), ["Overall", "Elephant", "Giraffe", "Human"])
    ax.set(
        xlabel="Supported test classes",
        ylabel="SDK AP50:95 (fraction)",
        title="YOLO26n/640: three seeds; exploratory seed-only 95% intervals",
    )
    fig.tight_layout()
    fig.savefig(run / "seed_summary.png", dpi=300)
    fig.savefig(run / "seed_summary.pdf")
    plt.close(fig)
    return run
