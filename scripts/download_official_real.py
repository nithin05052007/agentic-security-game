"""Acquire only the two explicitly approved official real-image archives.

Streaming/resumable downloads enforce an aggregate cap and preserve partial files
on failure. Nothing is deleted, overwritten, or extracted by this command.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml


def _save(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def validate_plan(root: Path, cfg: dict) -> Path:
    """Enforce the human-approved targets and aggregate byte limit before network IO."""
    names = {"conservation_drones_train_real.zip", "conservation_drones_test_real.zip"}
    allowed = {
        "https://lilawildlife.blob.core.windows.net/lila-wildlife/conservationdrones/v01/" + name
        for name in names
    }
    if set(cfg["archives"]) != allowed or len(cfg["archives"]) != 2:
        raise ValueError("Only the two approved real-data URLs are allowed")
    if type(cfg["max_total_bytes"]) is not int or not 0 < cfg["max_total_bytes"] <= 4_500_000_000:
        raise ValueError("Download cap exceeds the human-approved 4.5 GB")
    output = (root / cfg["output_dir"]).resolve()
    if not output.is_relative_to(root / "data/raw") or output == root / "data/raw":
        raise ValueError("Downloads must stay in a dedicated project data/raw directory")
    return output


def download(root: Path, cfg: dict) -> dict:
    """Download/resume bounded files, verifying lengths and server MD5 when supplied."""
    output = validate_plan(root, cfg)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "download_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {
            "status": "preparing",
            "approval": "Human approved official real-data download on 2026-10-25",
            "aggregate_cap_bytes": cfg["max_total_bytes"],
            "archives": {},
            "scope": "Official real image archives only; no extraction or simulation archive",
        }
    )
    if state.get("status") == "failed":
        state.setdefault("previous_failures", []).append(
            {key: state.get(key) for key in ("error_type", "error", "updated_utc")}
        )
        state.pop("error_type", None)
        state.pop("error", None)
    try:
        heads = {}
        for url in cfg["archives"]:
            with urllib.request.urlopen(
                urllib.request.Request(url, method="HEAD"), timeout=60
            ) as response:
                heads[url] = {
                    "bytes": int(response.headers["Content-Length"]),
                    "etag": response.headers.get("ETag"),
                    "content_md5": response.headers.get("Content-MD5"),
                }
        if sum(head["bytes"] for head in heads.values()) > cfg["max_total_bytes"]:
            raise ValueError("Official archive sizes exceed the approved aggregate cap")
        completed_bytes = 0
        for url in cfg["archives"]:
            name = Path(urllib.parse.urlparse(url).path).name
            target, partial = output / name, output / (name + ".partial")
            previous = state["archives"].get(name, {})
            head = heads[url]
            if target.exists():
                hasher = hashlib.sha256()
                with target.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        hasher.update(block)
                digest = hasher.hexdigest()
                if (
                    previous.get("status") != "completed"
                    or previous.get("sha256") != digest
                    or target.stat().st_size != head["bytes"]
                ):
                    raise ValueError(
                        "Existing archive does not match its completed download record"
                    )
                completed_bytes += head["bytes"]
                continue
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > head["bytes"] or (offset and previous.get("etag") != head["etag"]):
                raise ValueError("Partial archive size/ETag changed; refusing to discard it")
            sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
            if offset:
                with partial.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        sha.update(block)
                        md5.update(block)
            record = {"status": "downloading", "url": url, **head, "downloaded_bytes": offset}
            state["archives"][name] = record
            state.update(status="downloading", current_archive=name)
            _save(state_path, state)
            # Azure's older anonymous API supports If-Match, not If-Range.
            # Pin GET to the HEAD version and require a genuine partial response.
            headers = {"If-Match": head["etag"]}
            if offset:
                # Anonymous Azure requests use a legacy API version that requires
                # an explicit end byte. Open-ended ranges can return the full body.
                headers["Range"] = f"bytes={offset}-{head['bytes'] - 1}"
            request = urllib.request.Request(
                url, headers={key: value for key, value in headers.items() if value}
            )
            last_update = 0.0
            with urllib.request.urlopen(request, timeout=60) as response:
                if head["etag"] and response.headers.get("ETag") != head["etag"]:
                    raise ValueError("Archive ETag changed between HEAD and GET")
                if offset and (
                    response.status != 206
                    or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                ):
                    raise ValueError("Server did not honor resume; preserving partial archive")
                with partial.open("ab" if partial.exists() else "xb") as stream:
                    while block := response.read(1024 * 1024):
                        if (
                            completed_bytes + offset + len(block) > cfg["max_total_bytes"]
                            or offset + len(block) > head["bytes"]
                        ):
                            raise ValueError(
                                "Streaming response exceeded declared/approved byte limit"
                            )
                        stream.write(block)
                        sha.update(block)
                        md5.update(block)
                        offset += len(block)
                        if time.monotonic() - last_update >= 10:
                            record["downloaded_bytes"] = offset
                            state["downloaded_total_bytes"] = completed_bytes + offset
                            state["updated_utc"] = datetime.now(timezone.utc).isoformat()
                            _save(state_path, state)
                            last_update = time.monotonic()
            if offset != head["bytes"]:
                raise ValueError("Incomplete archive response; preserving partial file")
            if (
                head["content_md5"]
                and base64.b64encode(md5.digest()).decode() != head["content_md5"]
            ):
                raise ValueError("Archive differs from the official server Content-MD5")
            partial.rename(target)
            completed_bytes += offset
            record.update(
                status="completed",
                downloaded_bytes=offset,
                sha256=sha.hexdigest(),
                md5=base64.b64encode(md5.digest()).decode(),
                server_md5_verified=bool(head["content_md5"]),
            )
            _save(state_path, state)
            print(f"Completed {name}: {offset} bytes", flush=True)
        state.update(
            status="downloaded",
            downloaded_total_bytes=completed_bytes,
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        _save(state_path, state)
        return state
    except Exception as exc:
        state.update(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        _save(state_path, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--approved", action="store_true", help="Reflect actual human download approval"
    )
    args = parser.parse_args()
    if not args.approved:
        parser.error("This >1 GB acquisition requires the human's explicit approval")
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/official_real_data.yaml").read_text(encoding="utf-8"))
    download(root, cfg)
