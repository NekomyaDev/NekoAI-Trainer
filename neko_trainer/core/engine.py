"""Simplified training engine that honors the plan's contracts."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Any

from .state_machine import Action, EngineStatus, StateMachine
from ..logging.json_logger import JsonLogger


@dataclass
class AdapterReport:
    unet_time_ms: float
    vae_time_ms: float
    gpu_mem_max_mb: int
    gpu_mem_peak_mb: int


class Engine:
    def __init__(self, config: Dict[str, Any], logger: JsonLogger) -> None:
        self.config = config
        self.logger = logger
        self.state_machine = StateMachine()
        self.status = EngineStatus()
        self.metrics: Dict[str, Any] = {
            "loss": 1.0,
            "clip_score": 0.0,
            "aesthetic": 0.0,
        }

    def _simulate_adapter_report(self) -> AdapterReport:
        return AdapterReport(
            unet_time_ms=random.uniform(40, 80),
            vae_time_ms=random.uniform(10, 25),
            gpu_mem_max_mb=random.randint(6000, 9000),
            gpu_mem_peak_mb=random.randint(7000, 10000),
        )

    def _simulate_metrics(self, step: int) -> Dict[str, float]:
        decay = 0.98 ** step
        self.metrics["loss"] = max(0.01, self.metrics["loss"] * decay)
        self.metrics["clip_score"] = min(1.0, self.metrics["clip_score"] + 0.01)
        self.metrics["aesthetic"] = min(1.0, self.metrics["aesthetic"] + 0.015)
        return {
            "loss": round(self.metrics["loss"], 4),
            "clip_score": round(self.metrics["clip_score"], 4),
            "aesthetic": round(self.metrics["aesthetic"], 4),
        }

    def run(self, *, steps: int) -> Dict[str, Any]:
        self.logger.log("engine_start", {"steps": steps, "config": self.config["train"]})
        best_epoch = 0
        best_loss = float("inf")
        samples: list[str] = []
        for step in range(steps):
            self.status.step = step
            action = self.state_machine.next(self.status)
            self.logger.log("state_action", {"step": step, "action": action.name})
            adapter_report = self._simulate_adapter_report()
            self.logger.log("adapter_report", adapter_report.__dict__)
            metrics = self._simulate_metrics(step)
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                best_epoch = step
                samples.append(f"logs/sample_step_{step}.png")
            if action is Action.ERROR_FATAL:
                break
        self.logger.log("engine_complete", {"best_epoch": best_epoch, "best_loss": best_loss})
        return {
            "best_epoch": best_epoch,
            "best_metrics": {
                "loss": best_loss,
                "clip_score": self.metrics["clip_score"],
                "aesthetic": self.metrics["aesthetic"],
            },
            "samples": samples,
            "steps": steps,
            "state": self.state_machine.current_state.name,
        }
