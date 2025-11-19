"""WebSocket stream helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class Sample:
    type: str
    tag: str
    path: str


class WebsocketStreamer:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id

    def build_message(
        self,
        *,
        step: int,
        epoch: int,
        loss: float,
        lr: float,
        vram_used_mb: int,
        state: str,
        samples: List[Sample],
    ) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "step": step,
            "epoch": epoch,
            "loss": loss,
            "lr": lr,
            "vram_used_mb": vram_used_mb,
            "state": state,
            "samples": [sample.__dict__ for sample in samples],
        }
