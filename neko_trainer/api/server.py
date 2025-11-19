"""API server stubs for streaming training progress."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .websocket_stream import WebsocketStreamer, Sample


@dataclass
class RunEvent:
    step: int
    epoch: int
    loss: float
    lr: float
    vram_used_mb: int
    state: str
    samples: List[Sample]


class ApiServer:
    def __init__(self, run_id: str) -> None:
        self.streamer = WebsocketStreamer(run_id)
        self.events: List[Dict[str, Any]] = []

    def publish(self, event: RunEvent) -> Dict[str, Any]:
        message = self.streamer.build_message(
            step=event.step,
            epoch=event.epoch,
            loss=event.loss,
            lr=event.lr,
            vram_used_mb=event.vram_used_mb,
            state=event.state,
            samples=event.samples,
        )
        self.events.append(message)
        return message
