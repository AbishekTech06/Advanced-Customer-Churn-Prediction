"""Configuration loader and path resolution utilities for the churn project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML project configuration from disk.

    Args:
        config_path: Optional explicit path to a YAML config file. Defaults to
            ``configs/config.yaml`` under the repository root.

    Returns:
        Parsed configuration dictionary.
    """
    resolved_path = config_path or DEFAULT_CONFIG_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration format in {resolved_path}")
    return config


def get_raw_data_path(config: dict[str, Any] | None = None) -> Path:
    """Return the absolute path to the raw dataset CSV file."""
    cfg = config or load_config()
    data_cfg = cfg["data"]
    return PROJECT_ROOT / data_cfg["raw_dir"] / data_cfg["raw_filename"]


def get_processed_data_dir(config: dict[str, Any] | None = None) -> Path:
    """Return the absolute path to the processed data directory."""
    cfg = config or load_config()
    return PROJECT_ROOT / cfg["data"]["processed_dir"]


def get_reports_dir(config: dict[str, Any] | None = None) -> Path:
    """Return the absolute path to the reports output directory."""
    cfg = config or load_config()
    reports_rel = cfg.get("reports", {}).get("dir", "reports")
    return PROJECT_ROOT / reports_rel
