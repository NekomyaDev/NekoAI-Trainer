"""Sandbox runtime manager."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict
import json

from ..utils.files import ensure_dir, write_json


class SandboxMode(str, Enum):
    CLEAN = "clean"
    PERSISTENT = "persistent"
    LAYERED = "layered"


@dataclass
class SandboxLayout:
    root: Path
    bin: Path
    lib: Path
    cache: Path
    models: Path
    logs: Path
    configs: Path
    snapshots: Path


class SandboxManager:
    """Create and manage sandbox directories."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def layout(self) -> SandboxLayout:
        return SandboxLayout(
            root=self.root,
            bin=self.root / "bin",
            lib=self.root / "lib",
            cache=self.root / "cache",
            models=self.root / "models",
            logs=self.root / "logs",
            configs=self.root / "configs",
            snapshots=self.root / "snapshots",
        )

    def ensure(self, mode: SandboxMode) -> SandboxLayout:
        layout = self.layout()
        ensure_dir(layout.root)
        for path in [layout.bin, layout.lib, layout.cache, layout.models, layout.logs, layout.configs, layout.snapshots]:
            ensure_dir(path)
        manifest = {
            "mode": mode.value,
            "created": layout.root.stat().st_mtime,
            "paths": [str(layout.bin), str(layout.lib), str(layout.cache)],
        }
        write_json(layout.root / "manifest.json", manifest)
        if mode is SandboxMode.CLEAN:
            self._clear_transient(layout)
        elif mode is SandboxMode.LAYERED:
            self._create_layers(layout)
        return layout

    def _clear_transient(self, layout: SandboxLayout) -> None:
        for folder in [layout.cache, layout.logs]:
            for item in folder.glob("**/*"):
                if item.is_file():
                    item.unlink()

    def _create_layers(self, layout: SandboxLayout) -> None:
        ensure_dir(layout.root / "layers" / "base")
        ensure_dir(layout.root / "layers" / "project")
        ensure_dir(layout.root / "layers" / "run")

    def environment(self, layout: SandboxLayout) -> Dict[str, str]:
        return {
            "PYTHONPATH": str(layout.lib),
            "PIP_TARGET": str(layout.lib),
            "HF_HOME": str(layout.cache),
            "TORCH_HOME": str(layout.cache / "torch"),
            "MODEL_PATH": str(layout.models),
        }
