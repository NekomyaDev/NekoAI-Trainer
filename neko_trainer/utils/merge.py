"""Recursive dictionary merge helpers."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict


def deep_merge(*sources: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for src in sources:
        if not src:
            continue
        for key, value in src.items():
            if (
                key in result
                and isinstance(result[key], Mapping)
                and isinstance(value, Mapping)
            ):
                result[key] = deep_merge(result[key], value)  # type: ignore[arg-type]
            else:
                result[key] = value
    return result
