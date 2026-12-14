"""Shared utilities: configuration loading, logging setup and seeding."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
LOGGER_NAME = "prompt_injection"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load the YAML configuration and resolve project-relative paths.

    Args:
        config_path: Optional explicit path to the config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path) if config_path else CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration at {path} did not parse into a mapping.")
    return config


def resolve_path(config: Dict[str, Any], key: str) -> Path:
    """Resolve a path stored in ``config['paths'][key]`` to an absolute path."""
    rel = config["paths"][key]
    path = Path(rel)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of a file path if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def setup_logger(name: str = LOGGER_NAME, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a structured console logger (idempotent)."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        logger.addHandler(handler)
    return logger


def set_seed(seed: int) -> None:
    """Seed every relevant RNG for deterministic execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    # loky (joblib) probes physical cores at pool creation; that probe is denied in
    # restricted/sandboxed Windows sessions and emits a UserWarning that
    # LOKY_MAX_CPU_COUNT alone does not suppress. Set the cap and silence exactly
    # that message so unrelated warnings stay visible.
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
    warnings.filterwarnings(
        "ignore",
        message=r"Could not find the number of physical cores.*",
        category=UserWarning,
    )
    random.seed(seed)
    np.random.seed(seed)
    # Every scikit-learn estimator in this project also receives
    # ``random_state=seed`` explicitly (see models.py / embeddings_clustering.py).
    from sklearn.utils import check_random_state

    check_random_state(seed)


def save_json(payload: Dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a pretty-printed JSON file."""
    path = ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
    return path


def load_json(path: str | Path) -> Dict[str, Any]:
    """Read a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any) -> Any:
    """Fallback encoder for numpy scalars/arrays."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
