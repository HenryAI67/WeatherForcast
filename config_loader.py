"""Config loader with SIGHUP live reload support."""

from __future__ import annotations

import logging
import os
import signal
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_CONFIG: dict[str, Any] = {}
_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config from YAML file. Caches in module-level dict."""
    global _CONFIG
    config_path = Path(path) if path else _CONFIG_PATH

    if _CONFIG and not path:
        return _CONFIG

    with open(config_path) as f:
        _CONFIG = yaml.safe_load(f) or {}

    logger.info("Config loaded from %s", config_path)
    return _CONFIG


def reload_config(*_args) -> None:
    """Reload config on SIGHUP signal."""
    global _CONFIG
    _CONFIG = {}
    load_config()
    logger.info("Config reloaded via SIGHUP")


def setup_config_reload() -> None:
    """Register SIGHUP handler for live config reload."""
    try:
        signal.signal(signal.SIGHUP, reload_config)
    except (AttributeError, OSError):
        pass  # SIGHUP not available on Windows


def get(key: str, default: Any = None) -> Any:
    """Get a nested config value using dot notation. e.g. 'risk.max_bet_per_trade'"""
    cfg = load_config()
    keys = key.split(".")
    val = cfg
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k)
        else:
            return default
        if val is None:
            return default
    return val
