from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value: str | Path, *, root: str | Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def load_config(path: str | Path = "configs/hyperparameters.json") -> dict[str, Any]:
    source = resolve_path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("configuration root must be a mapping")
    return dict(value)


__all__ = ["PROJECT_ROOT", "load_config", "resolve_path"]
