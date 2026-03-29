"""I/O helpers for fc-vision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Write *data* to a JSON file, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=indent)


def load_json(path: str | Path) -> Any:
    """Load and return JSON from *path*."""
    with Path(path).open() as f:
        return json.load(f)
