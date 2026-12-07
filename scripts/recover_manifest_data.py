"""Restore only manifest-listed BIRDSAI frames from official unzipped storage.

A hard 900 MB aggregate byte cap includes image/annotation/listing responses.
No full archive is downloaded. The original sequence split is never changed.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import threading
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from PIL import Image

from asg.data.official import exclusion_reason, normalized_labels, read_mot_annotations

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://lilawildlife.blob.core.windows.net/lila-wildlife/"
CAP = 900_000_000
lock = threading.Lock()
used = 0
local = threading.local()


def fetch(url):
    global used
    if not hasattr(local, "session"):
        local.session = requests.Session()
    with local.session.get(url, stream=True, timeout=(15, 45)) as r:
        r.raise_for_status()
        declared = r.headers.get("Content-Length")
        length = int(declared) if declared else 2_000_000
        with lock:
            if used + length > CAP:
                raise RuntimeError("Recovery aggregate cap exceeded")
            used += length
        body = bytearray()
        for chunk in r.iter_content(65536):
            body.extend(chunk)
            if len(body) > length:
                raise RuntimeError("Server exceeded declared length")
        if declared and len(body) != length:
            raise RuntimeError("Truncated download")
        with lock:
            used -= length - len(body)
        return bytes(body)


def main():
    manifest_path = ROOT / "data/splits/manifest_official_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    destination = ROOT / manifest["dataset_dir"]
    raw = ROOT / "data/raw/recovered-manifest"
    raw.mkdir(parents=True, exist_ok=True)
    images = destination / "train/images"
    labels = destination / "train/labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    clips = {
        name.rsplit("_", 1)[0]
        for split in ["train", "val", "test"]
        for name in manifest[f"{split}_images"]
    }
    mapping = {}
    for prefix in [
        "conservationdrones/v01/TrainReal/annotations/",
        "conservationdrones/v01/conservationdrones-testset/TestReal/annotations/",
    ]:
        url = (
            BASE
            + "?"
            + urllib.parse.urlencode(
                {"restype": "container", "comp": "list", "prefix": prefix, "maxresults": 5000}
            )
        )
        listing = fetch(url)
        tree = ET.fromstring(listing)
        if tree.findtext("NextMarker"):
            raise RuntimeError("Unexpected paginated annotation list")
        for blob in tree.findall(".//Blob"):
            name = blob.findtext("Name")
            clip = Path(name).stem
            if clip in clips:
                if clip in mapping:
                    raise ValueError("Ambiguous annotation clip")
                mapping[clip] = name
    if set(mapping) != clips:
        raise ValueError(f"Missing clips: {clips - set(mapping)}")
    annotations = {}
    provenance = []
    for clip, name in sorted(mapping.items()):
        path = raw / f"{clip}.csv"
        if not path.exists():
            path.write_bytes(fetch(BASE + name))
        annotations[clip] = read_mot_annotations(
            path,
            animal_species_to_yolo={1: 1, 2: 4, 3: 2, 4: 0},
            human_class=1,
            animal_class=0,
            human_yolo_id=3,
        )
        provenance.append(
            {
                "url": BASE + name,
                "path": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    tasks = [
        (split, name) for split in ["train", "val", "test"] for name in manifest[f"{split}_images"]
    ]

    def recover(task):
        split, name = task
        clip, frame = name.rsplit("_", 1)
        index = int(frame.split(".")[0])
        url = BASE + mapping[clip].rsplit("/annotations/", 1)[0] + "/images/" + clip + "/" + name
        path = images / name
        if not path.exists():
            path.write_bytes(fetch(url))
        boxes = annotations[clip].get(index, [])
        reason = exclusion_reason(boxes, exclude_noisy=True)
        if reason:
            raise ValueError(
                f"Previously curated frame failed original annotation check: {name} {reason}"
            )
        with Image.open(path) as im:
            width, height = im.size
            im.verify()
        text = normalized_labels(boxes, width, height)
        label = labels / (Path(name).stem + ".txt")
        label.write_text("\n".join(text) + ("\n" if text else ""), encoding="utf-8")
        return {
            "split": split,
            "image": name,
            "url": url,
            "width": width,
            "height": height,
            "boxes": len(text),
            "human_boxes": sum(s.startswith("3 ") for s in text),
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "label_sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
        }

    records = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            for record in pool.map(recover, tasks):
                records.append(record)
                if len(records) % 100 == 0:
                    print(
                        f"Recovered {len(records)}/{len(tasks)} frames; downloaded {used / 1e6:.1f} MB",
                        flush=True,
                    )
    finally:
        (raw / "recovery.json").write_text(
            json.dumps(
                {
                    "status": "complete" if len(records) == len(tasks) else "incomplete",
                    "cap_bytes": CAP,
                    "downloaded_bytes_this_run": used,
                    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "annotation_sources": provenance,
                    "images": records,
                    "scope": "Official manifest frame/label reconstruction. This does not recover deleted trained weights or prove byte identity to lost files.",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print("Recovery complete:", len(records), "images;", used, "downloaded bytes", flush=True)


if __name__ == "__main__":
    main()
