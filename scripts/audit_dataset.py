"""Log measured Phase 1 dataset statistics with authorized source-snapshot provenance."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import yaml

from asg.data.birdsai import compute_dataset_statistics, load_dataset_records
from asg.data.leakage_check import check_split_leakage
from asg.perception.training import _git_state, _hash_file
from asg.utils.config import get_repo_root
from asg.utils.provenance import save_source_snapshot, source_hash, source_manifest


def main() -> None:
    """Measure the bundled subset without modifying the data or its split manifest."""
    root = get_repo_root()
    manifest = root / "data/splits/manifest_v2.json"
    metadata = root / "data/metadata/birdsai_sequence_sources.json"
    assignment = json.loads(manifest.read_text(encoding="utf-8"))["split_map"]
    images, annotations = load_dataset_records(root / "dataset")
    if set(images["image_name"]) != set(assignment):
        raise ValueError("Dataset and reviewed manifest contain different image names")
    inputs = {
        manifest.relative_to(root).as_posix(): _hash_file(manifest),
        metadata.relative_to(root).as_posix(): _hash_file(metadata),
    }
    for filename in images["image_path"]:
        image = Path(filename)
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        for path in (image, label):
            inputs[path.relative_to(root).as_posix()] = _hash_file(path)
    snapshot = source_manifest(root)
    digest = source_hash(snapshot)
    config = {
        "dataset": "dataset",
        "manifest": manifest.relative_to(root).as_posix(),
        "source_metadata": metadata.relative_to(root).as_posix(),
        "seed": 0,
        "seed_scope": "Deterministic enumeration; no stochastic sampling",
        "input_fingerprints": inputs,
        "source_hash": digest,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    sha, _ = _git_state(root)
    run = root / "results/E1_data" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    save_source_snapshot(root, run, snapshot)
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "git_sha.txt").write_text(
        (sha or "UNAVAILABLE: Git deferred by the human") + "\n", encoding="utf-8"
    )
    versions = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    )
    (run / "env.txt").write_text(
        "\n".join([platform.python_version(), platform.platform()] + versions) + "\n",
        encoding="utf-8",
    )
    images["split"] = images["image_name"].map(assignment)
    annotations["split"] = annotations["image_name"].map(assignment)
    stats = compute_dataset_statistics(images, annotations)
    stats["split_class_counts"] = {
        split: {name: int(count) for name, count in group["class_name"].value_counts().items()}
        for split, group in annotations.groupby("split")
    }
    stats["split_counts"] = {
        split: int(count) for split, count in images["split"].value_counts().items()
    }
    result = {
        "status": "completed",
        "seed": 0,
        "git_sha": sha,
        "source_hash": digest,
        "config_hash": config_hash,
        "provenance_mode": "source_snapshot",
        "statistics": stats,
        "leakage_check": check_split_leakage(manifest),
        "scope": "Bundled subset only; source from official annotation membership; no guessed dimensions",
        "unmeasured": ["Per-frame day/night metadata absent from bundled export"],
    }
    if source_hash(source_manifest(root)) != digest or any(
        _hash_file(root / name) != expected for name, expected in inputs.items()
    ):
        raise RuntimeError("Audit inputs changed while measuring")
    (run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run": str(run), "source_hash": digest, "statistics": stats}, indent=2))


if __name__ == "__main__":
    main()
