"""Extract and prepare already-approved, fully downloaded official real data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from asg.data.archives import extract_official_archives, file_hash
from asg.data.prepare_official import prepare_official_dataset
from asg.data.to_yolo import export_yolo_splits
from asg.utils.config import get_repo_root
from asg.utils.provenance import verify_source_snapshot


def _publish_profile(root: Path, record: dict) -> None:
    export_yolo_splits(
        root / record["manifest"], root / "data/splits/export_official_v1", root=root
    )
    (root / "configs/data.yaml").write_text(
        yaml.safe_dump({"dataset_dir": record["dataset_dir"], "manifest": record["manifest"]}),
        encoding="utf-8",
    )
    for name in ("training.yaml", "training_e1.yaml"):
        path = root / "configs" / name
        if path.is_file():
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            cfg.update(dataset_dir=record["dataset_dir"], manifest=record["manifest"])
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def prepare(*, extract: bool, root: Path | None = None) -> dict:
    """Prepare a new version or verify and reuse a previously completed conversion."""
    root = (root or get_repo_root()).resolve()
    acquisition = yaml.safe_load(
        (root / "configs/official_real_data.yaml").read_text(encoding="utf-8")
    )
    cfg = yaml.safe_load((root / "configs/official_dataset.yaml").read_text(encoding="utf-8"))
    raw = (root / cfg["raw_dir"]).resolve()
    if not raw.is_relative_to(root / "data/raw"):
        raise ValueError("Raw dataset directory must stay inside the project")
    extraction_state = raw / "extraction_state.json"
    conversion_state = raw / "conversion_state.json"
    if conversion_state.is_file():
        record = json.loads(conversion_state.read_text(encoding="utf-8"))
        if record["status"] == "completed":
            run = Path(record["run_dir"]).resolve()
            dataset = (root / record["dataset_dir"]).resolve()
            manifest = (root / record["manifest"]).resolve()
            if (
                not run.is_relative_to(root / "results")
                or not dataset.is_relative_to(root / "data/processed")
                or not manifest.is_relative_to(root / "data/splits")
            ):
                raise ValueError("Recorded conversion paths escaped the project")
            if file_hash(manifest) != record["manifest_sha256"]:
                raise ValueError("Converted manifest changed")
            saved_config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
            if cfg != saved_config["config"]:
                raise ValueError("Curation settings changed; publish a new dataset version")
            verify_source_snapshot(run, record["source_hash"])
            fingerprints = json.loads(
                (run / "processed_fingerprints.json").read_text(encoding="utf-8")
            )
            for relative, expected in fingerprints.items():
                path = (dataset / relative).resolve()
                if not path.is_relative_to(dataset) or file_hash(path) != expected:
                    raise ValueError("Converted dataset changed")
            _publish_profile(root, record)
            return record
    existing = (
        json.loads(extraction_state.read_text(encoding="utf-8"))
        if extraction_state.exists()
        else {}
    )
    if existing.get("status") != "extracted":
        if not extract:
            raise ValueError("Pass --extract after both approved archives finish downloading")
        extract_official_archives(raw, max_bytes=acquisition["max_extracted_bytes"])
    record = prepare_official_dataset(cfg, root)
    conversion_state.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    # Change the primary profile only after the new dataset is complete and
    # verified. This occurs before any frozen training matrix begins.
    _publish_profile(root, record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract approved completed archives with configured limits",
    )
    args = parser.parse_args()
    result = prepare(extract=args.extract)
    print(
        json.dumps(
            {
                "status": result["status"],
                "run_dir": result["run_dir"],
                "statistics": result["statistics"],
            },
            indent=2,
        )
    )
