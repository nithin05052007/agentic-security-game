"""Offline regression checks for bounded manifest recovery downloads."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "recover_manifest_data",
    Path(__file__).resolve().parents[2] / "scripts/recover_manifest_data.py",
)
assert SPEC and SPEC.loader
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class Response:
    def __init__(self, chunks, length=None):
        self.chunks = chunks
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def raise_for_status(self):
        return None

    def iter_content(self, size):
        return iter(self.chunks)


def mock_response(monkeypatch, response, cap=3_000_000):
    monkeypatch.setattr(recovery, "used", 0)
    monkeypatch.setattr(recovery, "CAP", cap)
    recovery.local.session = SimpleNamespace(get=lambda *a, **k: response)


def test_missing_length_uses_bounded_reservation(monkeypatch):
    mock_response(monkeypatch, Response([b"abc"]))
    assert recovery.fetch("https://example.invalid") == b"abc"
    assert recovery.used == 3


def test_declared_length_exceeding_cap_is_rejected(monkeypatch):
    mock_response(monkeypatch, Response([b"abc"], length=3), cap=2)
    with pytest.raises(RuntimeError, match="cap exceeded"):
        recovery.fetch("https://example.invalid")


def test_truncated_body_never_accepted(monkeypatch):
    mock_response(monkeypatch, Response([b"a"], length=2))
    with pytest.raises(RuntimeError, match="Truncated"):
        recovery.fetch("https://example.invalid")


def test_body_larger_than_declared_never_accepted(monkeypatch):
    mock_response(monkeypatch, Response([b"abc"], length=2))
    with pytest.raises(RuntimeError, match="exceeded"):
        recovery.fetch("https://example.invalid")
