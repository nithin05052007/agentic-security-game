"""Sequential local training-data expansion, bounded fit and validation-gated test."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    from asg.data.expand_training import expand_training
    from asg.perception.evaluation import run_evaluation
    from asg.perception.training import prepare_training, run_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    data_config = yaml.safe_load(
        (ROOT / "configs/expanded_detector_data.yaml").read_text(encoding="utf-8")
    )
    training_config = yaml.safe_load(
        (ROOT / "configs/expanded_detector_training.yaml").read_text(encoding="utf-8")
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    ledger = ROOT / "outputs/expanded-detector" / stamp
    ledger.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "preparing_data",
        "seed": training_config["seed"],
        "ledger": str(ledger),
        "aspirational_target_mAP50": 0.90,
        "target_is_guaranteed": False,
        "authorization": "Human requested expanded improvement and said to take needed time on 2026-10-26",
        "training_budget_minutes": training_config["max_minutes"],
    }
    save(ledger / "state.json", state)
    try:
        if (ROOT / data_config["manifest"]).exists():
            manifest = json.loads((ROOT / data_config["manifest"]).read_text(encoding="utf-8"))
            expansion_run = ROOT / manifest["expansion_run"]
            data = json.loads((expansion_run / "metrics.json").read_text(encoding="utf-8"))
            expected = hashlib.sha256(json.dumps(data_config, sort_keys=True).encode()).hexdigest()
            if data["status"] != "completed" or data["config_hash"] != expected:
                raise ValueError("Existing expansion does not match this plan")
            files = json.loads((expansion_run / "files.json").read_text(encoding="utf-8"))
            for relative, digest in files.items():
                if (
                    hashlib.sha256(
                        (ROOT / data_config["dataset_dir"] / relative).read_bytes()
                    ).hexdigest()
                    != digest
                ):
                    raise ValueError("Existing expanded data changed")
        else:
            data = expand_training(data_config, ROOT)
        state["data"] = data
        preflight = prepare_training(training_config, ROOT)
        if preflight["execution_blockers"]:
            raise ValueError(str(preflight["execution_blockers"]))
        state.update(
            status="prepared",
            config_hash=preflight["config_hash"],
            split_counts=preflight["split_counts"],
        )
        save(ledger / "state.json", state)
        print(
            json.dumps({"status": "prepared", "ledger": str(ledger), "data": data}, indent=2),
            flush=True,
        )
        if not args.execute:
            return
        training_config["execute"] = True
        state["status"] = "training"
        save(ledger / "state.json", state)
        training = run_training(training_config, ROOT)
        state["training"] = training
        if training["status"] != "completed":
            state.update(
                status="training_budget_reached",
                next_action="Inspect partial fit; do not call it completed or replace defaults",
            )
            save(ledger / "state.json", state)
            return
        baseline_path = (
            ROOT / "results/detector_recovery_capacity_training/20261026T141203832810Z/metrics.json"
        )
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["validation_metrics"][
            "metrics/mAP50-95(B)"
        ]
        candidate = training["validation_metrics"]["metrics/mAP50-95(B)"]
        state["validation_selection"] = {
            "baseline_ap50_95": baseline,
            "candidate_ap50_95": candidate,
            "rule": "Same byte-identical validation set; test only a completed candidate with improved validation AP50:95",
        }
        if candidate <= baseline:
            state.update(
                status="candidate_not_selected",
                reason="Validation did not improve; test was not run and no default changed",
            )
        else:
            state["status"] = "evaluating"
            save(ledger / "state.json", state)
            evaluation = run_evaluation(
                {
                    "training_run": Path(training["run_dir"]).relative_to(ROOT).as_posix(),
                    "output_root": "results/expanded_detector_evaluation",
                    "seed": training_config["seed"],
                    "max_minutes": 10,
                    "execute": True,
                    "provenance_mode": "source_snapshot",
                    "options": {
                        "imgsz": training_config["options"]["imgsz"],
                        "device": "0",
                        "conf": 0.001,
                        "iou": 0.7,
                        "batch": 4,
                        "workers": 0,
                        "half": False,
                        "plots": True,
                        "max_det": 300,
                    },
                },
                ROOT,
            )
            state.update(
                status="evaluated",
                evaluation=evaluation,
                target_reached=evaluation["evaluation"]["metrics"]["mAP50"] >= 0.90,
            )
        save(ledger / "state.json", state)
        print(json.dumps({"status": state["status"], "ledger": str(ledger)}, indent=2))
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        save(ledger / "state.json", state)
        raise


if __name__ == "__main__":
    main()
