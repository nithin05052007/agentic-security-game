"""Regression tests for repository audit honesty and failure handling."""

import importlib.util
from pathlib import Path

import pytest

AUDIT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "audit_repo.py"
AUDIT_SPEC = importlib.util.spec_from_file_location("audit_repo", AUDIT_PATH)
assert AUDIT_SPEC is not None and AUDIT_SPEC.loader is not None
audit_repo = importlib.util.module_from_spec(AUDIT_SPEC)
AUDIT_SPEC.loader.exec_module(audit_repo)


def test_legacy_audit_fails_if_root_copy_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Legacy checks must not silently skip an unpaired source file."""
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "old.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(audit_repo, "ROOT", tmp_path)

    assert audit_repo.check_legacy() is False
    assert "no root-level original" in capsys.readouterr().out


def test_legacy_audit_checks_matching_root_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matching root and legacy source files pass the integrity check."""
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    source = "value = 1\n"
    (legacy_dir / "old.py").write_text(source, encoding="utf-8")
    (tmp_path / "old.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr(audit_repo, "ROOT", tmp_path)

    assert audit_repo.check_legacy() is True


def test_gpu_environment_is_excluded_from_repository_scan(tmp_path, monkeypatch) -> None:
    """Third-party environment examples and binaries are not project source."""
    environment = tmp_path / "venv-gpu" / "Lib"
    environment.mkdir(parents=True)
    assignment = "api_" + "key = 'examplecredentialvalue'\n"
    (environment / "third_party.py").write_text(assignment, encoding="utf-8")
    monkeypatch.setattr(audit_repo, "ROOT", tmp_path)
    assert audit_repo.scan_secrets() is True
    assert audit_repo.check_large_files(limit_mb=0) == []
