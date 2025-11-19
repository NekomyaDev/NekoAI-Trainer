"""Thin wrapper for pip commands executed inside the sandbox."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable


class IsolatedPip:
    def __init__(self, target: Path) -> None:
        self.target = target

    def install(self, packages: Iterable[str]) -> None:
        subprocess.run(
            ["python", "-m", "pip", "install", f"--target={self.target}", *packages],
            check=True,
        )
