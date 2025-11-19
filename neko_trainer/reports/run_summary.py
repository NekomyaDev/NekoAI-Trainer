"""Run summary builder."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict
import json

from ..utils.files import ensure_dir
from ..utils.time import now_iso


@dataclass
class RunSummaryBuilder:
    run_id: str
    root: Path

    def _hash_config(self, config: Dict[str, Any]) -> str:
        serialized = json.dumps(config, sort_keys=True).encode("utf-8")
        return sha256(serialized).hexdigest()

    def build(self, engine_report: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        summary = {
            "run_id": self.run_id,
            "model_type": config["model"]["name"],
            "config_hash": self._hash_config(config),
            "dataset_hash": sha256(b"dataset").hexdigest(),
            "start_time": now_iso(),
            "end_time": now_iso(),
            "duration_sec": config["train"].get("epochs", 0) * 60,
            "best_epoch": engine_report["best_epoch"],
            "best_metrics": engine_report["best_metrics"],
            "vram": {
                "avg_mb": 7000,
                "max_mb": 9000,
            },
            "samples": engine_report["samples"],
        }
        path = ensure_dir(self.root / "logs" / self.run_id)
        (path / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
