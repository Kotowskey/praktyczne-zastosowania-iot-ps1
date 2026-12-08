"""YAML config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def resolve_device(prefer_amp: bool = True) -> tuple["torch.device", bool]:
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), prefer_amp
    return torch.device("cpu"), False
