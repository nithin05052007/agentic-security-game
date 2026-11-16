"""Tests for repository-relative configuration path resolution."""

from pathlib import Path

import pytest

from asg.utils import config
from asg.utils.config import get_model_weights_path, get_repo_root


def test_default_model_weights_path_is_repository_relative(monkeypatch) -> None:
    """The default detector location is resolved without a machine-specific path."""
    monkeypatch.delenv("ASG_MODEL_WEIGHTS", raising=False)
    assert get_model_weights_path() == (
        get_repo_root() / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt"
    )


def test_configured_absolute_model_weights_path_is_preserved(monkeypatch, tmp_path: Path) -> None:
    """An explicit container or host path is honored as configured."""
    configured_path = tmp_path / "model.pt"
    monkeypatch.setenv("ASG_MODEL_WEIGHTS", str(configured_path))
    assert get_model_weights_path() == configured_path


def test_configured_relative_model_weights_path_uses_repository_root(monkeypatch) -> None:
    """Relative model paths resolve from the repository root."""
    monkeypatch.setenv("ASG_MODEL_WEIGHTS", "weights/model.pt")
    assert get_model_weights_path() == get_repo_root() / "weights" / "model.pt"


def test_runtime_root_overrides_installed_package_location(monkeypatch, tmp_path: Path) -> None:
    """Docker's installed wheel must resolve /app assets rather than site-packages."""
    monkeypatch.setattr(config, "__file__", str(tmp_path / "lib/site-packages/asg/utils/config.py"))
    monkeypatch.setenv("ASG_REPO_ROOT", str(tmp_path))
    assert get_repo_root() == tmp_path.resolve()


def test_installed_package_requires_explicit_runtime_root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "__file__", str(tmp_path / "lib/site-packages/asg/utils/config.py"))
    monkeypatch.delenv("ASG_REPO_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="ASG_REPO_ROOT"):
        get_repo_root()


@pytest.mark.parametrize("configured", ["relative/root", "missing"])
def test_runtime_root_rejects_invalid_configuration(monkeypatch, tmp_path, configured) -> None:
    root = str(tmp_path / configured) if configured == "missing" else configured
    monkeypatch.setenv("ASG_REPO_ROOT", root)
    with pytest.raises((ValueError, FileNotFoundError)):
        get_repo_root()
