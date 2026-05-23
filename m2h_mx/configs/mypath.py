"""Utility helpers for resolving dataset locations."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict


def get_dataset_root(name: str, default: str | Path = "data") -> Path:
    env_var = f"{name.upper()}_DATA_ROOT"
    if env_var in os.environ:
        return Path(os.environ[env_var]).expanduser().resolve()
    return Path(default).expanduser().resolve()


DATA_ROOTS: Dict[str, Path] = {
    "nyudv2": get_dataset_root("nyudv2", "data/nyu_depth_v2"),
    "scannet": get_dataset_root("scannet", "data/scannet"),
    "cityscapes": get_dataset_root("cityscapes", "data/cityscapes"),
}


__all__ = ["get_dataset_root", "DATA_ROOTS"]
