"""Finite state machine that drives the engine actions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class EngineState(Enum):
    INIT = auto()
    TRAINING = auto()
    OOM_RECOVERY = auto()
    DEGRADED_TRAINING = auto()
    ERROR_FATAL = auto()


class Action(Enum):
    START_TRAINING = auto()
    CONTINUE = auto()
    ENTER_OOM_RECOVERY = auto()
    APPLY_PRECISION_DOWNGRADE = auto()
    APPLY_DEGRADED_MODE = auto()
    ERROR_FATAL = auto()
    RETRY_STEP = auto()
    RESTART_OPTIMIZER = auto()
    RELOAD_EMA = auto()
    LOWER_LR = auto()
    RESUME_FROM_SNAPSHOT = auto()


@dataclass
class EngineStatus:
    step: int = 0
    last_error: str | None = None
    oom_events: int = 0
    precision: str = "fp16"
    current_state: EngineState = EngineState.INIT


class StateMachine:
    def __init__(self) -> None:
        self.current_state = EngineState.INIT
        self.oom_counter = 0

    def next(self, status: EngineStatus) -> Action:
        if self.current_state is EngineState.INIT:
            self.current_state = EngineState.TRAINING
            status.current_state = self.current_state
            return Action.START_TRAINING

        if status.last_error == "OOM":
            self.oom_counter += 1
            self.current_state = EngineState.OOM_RECOVERY
            status.current_state = self.current_state
            if self.oom_counter >= 3:
                self.current_state = EngineState.ERROR_FATAL
                status.current_state = self.current_state
                return Action.ERROR_FATAL
            return Action.ENTER_OOM_RECOVERY

        if status.last_error == "DEGRADED":
            self.current_state = EngineState.DEGRADED_TRAINING
            status.current_state = self.current_state
            return Action.APPLY_DEGRADED_MODE

        if self.current_state is EngineState.OOM_RECOVERY:
            self.current_state = EngineState.TRAINING
            status.current_state = self.current_state
            return Action.RETRY_STEP

        if self.current_state is EngineState.DEGRADED_TRAINING:
            status.current_state = self.current_state
            return Action.LOWER_LR

        status.current_state = self.current_state
        return Action.CONTINUE
