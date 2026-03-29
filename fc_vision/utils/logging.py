"""Logging utilities for fc-vision."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logger(
    name: str = "fc_vision",
    output_dir: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return a logger.

    Adds a console handler and optionally a file handler if *output_dir*
    is provided.

    Args:
        name: Logger name (default ``"fc_vision"``).
        output_dir: If given, also write logs to ``<output_dir>/train.log``.
        level: Logging level (default ``INFO``).

    Returns:
        Configured :class:`logging.Logger`.
    """
    fmt = logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # don't double-log to root

    if not logger.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(fmt)
        logger.addHandler(console)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(output_dir / "train.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
