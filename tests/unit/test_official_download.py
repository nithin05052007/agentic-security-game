"""Bounded downloader regressions with in-memory fake HTTP; no network requests."""

import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/download_official_real.py"
    spec = importlib.util.spec_from_file_location("official_download_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config():
    prefix = "https://lilawildlife.blob.core.windows.net/lila-wildlife/conservationdrones/v01/"
    return {
        "output_dir": "data/raw/fixture",
        "max_total_bytes": 1000,
        "archives": [
            prefix + f"conservation_drones_{split}_real.zip" for split in ("train", "test")
        ],
    }


def test_download_cap_is_checked_before_bodies_are_read(tmp_path, monkeypatch):
    module = _module()
    methods = []

    class Head(io.BytesIO):
        headers = {"Content-Length": "600", "ETag": "fixture"}

    def fake(request, **kwargs):
        methods.append(request.get_method())
        return Head()

    monkeypatch.setattr(module.urllib.request, "urlopen", fake)
    with pytest.raises(ValueError, match="aggregate cap"):
        module.download(tmp_path, _config())
    assert methods == ["HEAD", "HEAD"]
    assert not list((tmp_path / "data/raw/fixture").glob("*.partial"))


def test_download_verifies_lengths_hashes_and_reuses_completed_files(tmp_path, monkeypatch):
    module = _module()
    content = b"Artificial archive response; not a real ZIP"

    class Response(io.BytesIO):
        status = 200
        headers = {
            "Content-Length": str(len(content)),
            "ETag": "fixture",
            "Content-MD5": base64.b64encode(
                hashlib.md5(content, usedforsecurity=False).digest()
            ).decode(),
        }

    requests = []

    def fake(request, **kwargs):
        requests.append(request.get_method())
        return Response(content)

    monkeypatch.setattr(module.urllib.request, "urlopen", fake)
    result = module.download(tmp_path, _config())
    assert result["status"] == "downloaded"
    assert result["downloaded_total_bytes"] == 2 * len(content)
    assert all(record["server_md5_verified"] for record in result["archives"].values())
    requests.clear()
    module.download(tmp_path, _config())
    assert requests == ["HEAD", "HEAD"]
    saved = json.loads((tmp_path / "data/raw/fixture/download_state.json").read_text())
    assert all(
        record["sha256"] == hashlib.sha256(content).hexdigest()
        for record in saved["archives"].values()
    )


def test_unapproved_archive_or_escaping_output_is_rejected(tmp_path):
    module = _module()
    cfg = _config()
    cfg["archives"][0] = cfg["archives"][0].replace("train_real", "train_simulation")
    with pytest.raises(ValueError, match="approved"):
        module.validate_plan(tmp_path, cfg)
    cfg = _config()
    cfg["output_dir"] = "../outside"
    with pytest.raises(ValueError, match="data/raw"):
        module.validate_plan(tmp_path, cfg)


def test_interrupted_body_resumes_without_redownloading_received_bytes(tmp_path, monkeypatch):
    module = _module()
    content = b"Artificial response split across two HTTP requests"
    received = 0
    first = True
    ranges = []

    class Response(io.BytesIO):
        def __init__(self, payload, *, offset=0):
            super().__init__(payload)
            self.status = 206 if offset else 200
            self.headers = {"Content-Length": str(len(content)), "ETag": "fixture"}
            if offset:
                self.headers["Content-Range"] = f"bytes {offset}-{len(content) - 1}/{len(content)}"

    def fake(request, **kwargs):
        nonlocal first, received
        if request.get_method() == "HEAD":
            return Response(b"")
        value = request.get_header("Range")
        normalized = {key.lower(): value for key, value in request.header_items()}
        assert normalized.get("if-match") == "fixture"
        assert "if-range" not in normalized
        ranges.append(value)
        if first:
            first = False
            received += 10
            return Response(content[:10])
        offset = int(value.removeprefix("bytes=").split("-")[0]) if value else 0
        received += len(content) - offset
        return Response(content[offset:], offset=offset)

    monkeypatch.setattr(module.urllib.request, "urlopen", fake)
    with pytest.raises(ValueError, match="Incomplete archive response"):
        module.download(tmp_path, _config())
    result = module.download(tmp_path, _config())
    assert f"bytes=10-{len(content) - 1}" in ranges
    assert received == 2 * len(content)
    assert result["status"] == "downloaded"
    assert result["previous_failures"][0]["error_type"] == "ValueError"


def test_integrity_failures_are_not_automatically_retried():
    path = Path(__file__).resolve().parents[2] / "scripts/run_phase1_pipeline.py"
    spec = importlib.util.spec_from_file_location("pipeline_retry_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.retryable_download(
        {
            "error_type": "ValueError",
            "error": "Incomplete archive response; preserving partial file",
        }
    )
    assert not module.retryable_download(
        {"error_type": "ValueError", "error": "Partial archive size/ETag changed"}
    )
    assert not module.retryable_download(
        {
            "error_type": "ValueError",
            "error": "Streaming response exceeded declared/approved byte limit",
        }
    )


def test_pipeline_rerun_preserves_previous_stage_log(tmp_path, monkeypatch):
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[2] / "scripts/run_phase1_pipeline.py"
    spec = importlib.util.spec_from_file_location("pipeline_log_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = tmp_path / "prepare-data.log"
    old.write_text("Prior unit-test failure evidence")
    monkeypatch.setattr(
        module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    module._run(tmp_path, tmp_path, "prepare-data", ["fixture-no-process"], 1)
    assert old.read_text() == "Prior unit-test failure evidence"
    pointer = json.loads((tmp_path / "current-log.json").read_text())
    assert Path(pointer["log"]) != old
    assert Path(pointer["log"]).is_file()
