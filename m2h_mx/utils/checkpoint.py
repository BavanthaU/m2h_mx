"""Checkpoint save/load helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch


def save_checkpoint(state: Dict[str, object], path: str) -> None:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, ckpt_path)


def load_checkpoint(path: str, map_location: str | None = None) -> Dict[str, object]:
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint '{path}' not found.")
    return torch.load(ckpt_path, map_location=map_location)


__all__ = ["save_checkpoint", "load_checkpoint"]
