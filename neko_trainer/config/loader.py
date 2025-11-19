"""Configuration loader that honors the layered merge order in the plan."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import json

import tomli
import yaml

from ..utils.merge import deep_merge

MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "sd15": {
        "model": {"name": "sd15", "resolution": 512},
        "train": {"epochs": 10, "lr": 1e-4},
    },
    "sdxl": {
        "model": {"name": "sdxl", "resolution": 1024},
        "train": {"epochs": 8, "lr": 5e-5},
    },
    "sd3": {
        "model": {"name": "sd3", "resolution": 1024},
        "train": {"epochs": 6, "lr": 3e-5},
    },
}


DEFAULT_PATTERN: Dict[str, Any] = {
    "autotune": {
        "apply": False,
    }
}


def _load_user_config(path: Path | None) -> Dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if path.suffix == ".toml":
        return tomli.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported config format: {path.suffix}")


def _load_optional_json(path: Path | None) -> Dict[str, Any]:
    if not path:
        return {}
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _vram_profile_from_hardware(gpu_vram_gb: int | None) -> Dict[str, Any]:
    if gpu_vram_gb is None:
        return {}
    if gpu_vram_gb <= 8:
        return {"train": {"microbatch": 1, "gradient_accumulation": 8, "precision": "bf16"}}
    if gpu_vram_gb <= 16:
        return {"train": {"microbatch": 2, "gradient_accumulation": 4, "precision": "fp16"}}
    return {"train": {"microbatch": 4, "gradient_accumulation": 1, "precision": "fp32"}}


def load_config(
    *,
    model_type: str,
    user_config_path: Path | None,
    vram_profile_path: Path | None = None,
    pattern_path: Path | None = None,
    gpu_vram_gb: int | None = None,
) -> Dict[str, Any]:
    """Load and merge the config layers."""

    model_defaults = MODEL_DEFAULTS.get(model_type.lower())
    if not model_defaults:
        raise ValueError(f"Unknown model type: {model_type}")

    user_config = _load_user_config(user_config_path)
    vram_profile = (
        _load_optional_json(vram_profile_path)
        if vram_profile_path
        else _vram_profile_from_hardware(gpu_vram_gb)
    )
    pattern_config = _load_optional_json(pattern_path) if pattern_path else DEFAULT_PATTERN

    return deep_merge(model_defaults, vram_profile, user_config, pattern_config)
