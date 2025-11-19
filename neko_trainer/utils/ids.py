"""Helpers for generating deterministic identifiers."""
from __future__ import annotations

import uuid


def generate_run_id() -> str:
    """Return a UUID4 string."""
    return str(uuid.uuid4())
