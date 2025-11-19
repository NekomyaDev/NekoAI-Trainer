"""Utility helpers for filesystem operations."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json


def ensure_dir(path: Path) -> Path:
    """Ensure that a directory exists and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)
