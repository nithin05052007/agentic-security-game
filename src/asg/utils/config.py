"""Configuration loading and path resolution using pathlib."""

import os
from pathlib import Path
from typing import Any

import yaml


def get_repo_root() -> Path:
    """Resolve runtime assets for source checkouts and installed packages (SPEC §10).

    ASG_REPO_ROOT must name an existing absolute directory when supplied. Installed
    packages require it because package location does not identify runtime data.
    """
    configured_root = os.environ.get("ASG_REPO_ROOT")
    if configured_root:
        root = Path(configured_root).expanduser()
        if not root.is_absolute():
            raise ValueError("ASG_REPO_ROOT must be an absolute directory")
        if not root.is_dir():
            raise FileNotFoundError(f"ASG_REPO_ROOT directory not found: {root}")
        return root.resolve()
    source_root = Path(__file__).resolve().parents[3]
    if (source_root / "pyproject.toml").is_file():
        return source_root
    raise RuntimeError("Set ASG_REPO_ROOT to the runtime asset directory for an installed package")


def get_model_weights_path() -> Path:
    """Resolve detector weights from ASG_MODEL_WEIGHTS or the repository default."""
    configured_path = os.environ.get("ASG_MODEL_WEIGHTS")
    if configured_path:
        path = Path(configured_path).expanduser()
        return path if path.is_absolute() else get_repo_root() / path
    return get_repo_root() / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt"


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    if not config_path.is_absolute():
        config_path = get_repo_root() / config_path
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
