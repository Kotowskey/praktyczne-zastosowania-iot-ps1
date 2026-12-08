"""Artifact metadata sidecars for detector exports."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write_metadata(
    path: str | Path,
    *,
    model_id: str,
    model_version: str,
    input_size: int = 640,
    dataset_snapshot_id: str = "",
    detector: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    meta: dict[str, Any] = {
        "detector_model_id" if detector else "model_id": model_id,
        "detector_model_version" if detector else "model_version": model_version,
        "git_commit": git_commit(),
        "dataset_snapshot_id": dataset_snapshot_id,
        "input_size": input_size,
    }
    if extra:
        meta.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path
