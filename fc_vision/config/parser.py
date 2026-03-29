"""Config loading and merging for fc-vision.

Resolution order (later overrides earlier):
  1. Built-in defaults  (fc_vision/config/defaults.py)
  2. YAML file          (--config path/to/experiment.yaml)
  3. CLI dot-notation   (training.lr=0.001 model.backbone.depth=101)

Example::

    cfg = load_config("configs/classification/resnet50_imagenet.yaml",
                      overrides=["training.epochs=5", "training.batch_size=8"])
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

try:
    from omegaconf import DictConfig, OmegaConf
    _OMEGACONF = True
except ImportError:
    _OMEGACONF = False

from fc_vision.config.defaults import DEFAULTS


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _apply_dotlist(cfg: dict, overrides: list[str]) -> dict:
    """Apply dot-notation overrides like ``"training.lr=0.001"``."""
    for override in overrides:
        if "=" not in override:
            raise ValueError(
                f"CLI override must be in 'key=value' format, got: {override!r}"
            )
        key_path, _, raw_value = override.partition("=")
        keys = key_path.strip().split(".")

        # Parse value: try int, float, bool, then keep as string
        value: Any
        stripped = raw_value.strip()
        if stripped.lower() == "true":
            value = True
        elif stripped.lower() == "false":
            value = False
        elif stripped.lower() in ("null", "none", "~"):
            value = None
        else:
            for cast in (int, float):
                try:
                    value = cast(stripped)
                    break
                except ValueError:
                    pass
            else:
                value = stripped

        # Navigate and set
        node = cfg
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value

    return cfg


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
) -> dict:
    """Load an experiment YAML and merge with defaults + CLI overrides.

    Args:
        path: Path to the YAML config file.
        overrides: Optional list of dot-notation overrides,
                   e.g. ``["training.epochs=5", "optimizer.lr=1e-4"]``.

    Returns:
        Merged config as a plain Python dict.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    if _OMEGACONF:
        file_cfg = OmegaConf.to_container(
            OmegaConf.load(path), resolve=True, throw_on_missing=False
        )
    else:
        import yaml
        with path.open() as f:
            file_cfg = yaml.safe_load(f) or {}

    cfg = _deep_merge(DEFAULTS, file_cfg)

    if overrides:
        cfg = _apply_dotlist(cfg, overrides)

    return cfg


def config_from_dict(d: dict, overrides: list[str] | None = None) -> dict:
    """Merge an in-memory dict with defaults + optional CLI overrides."""
    cfg = _deep_merge(DEFAULTS, d)
    if overrides:
        cfg = _apply_dotlist(cfg, overrides)
    return cfg
