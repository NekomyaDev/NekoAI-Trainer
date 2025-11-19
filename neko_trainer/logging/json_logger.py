"""Structured JSON logger used by the engine and CLI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import json

from ..utils.files import ensure_dir
from ..utils.time import now_iso


class JsonLogger:
    def __init__(self, run_id: str, root: Path) -> None:
        self.run_id = run_id
        self.path = ensure_dir(root / "logs" / run_id)
        self.file = (self.path / "events.jsonl").open("a", encoding="utf-8")

    def log(self, event: str, payload: Dict[str, Any] | None = None) -> None:
        message = {
            "timestamp": now_iso(),
            "run_id": self.run_id,
            "event": event,
            "payload": payload or {},
        }
        self.file.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()
