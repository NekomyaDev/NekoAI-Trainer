"""A lightweight run registry used by the CLI and engine."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..utils.files import ensure_dir, read_json, write_json


class RunRegistry:
    """Persist run metadata in a JSON file inside the sandbox."""

    def __init__(self, root: Path) -> None:
        self.path = ensure_dir(root / "experiments") / "registry.json"
        self._cache: Dict[str, Any] | None = None

    def _load(self) -> Dict[str, Any]:
        if self._cache is None:
            self._cache = read_json(self.path) or {}
        return self._cache

    def register(self, run_id: str, payload: Dict[str, Any]) -> None:
        data = self._load()
        data[run_id] = payload
        write_json(self.path, data)

    def get(self, run_id: str) -> Dict[str, Any] | None:
        return self._load().get(run_id)

    def all(self) -> Dict[str, Any]:
        return dict(self._load())
