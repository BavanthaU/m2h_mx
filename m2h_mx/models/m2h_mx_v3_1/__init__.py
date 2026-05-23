from __future__ import annotations

from .model import DINO_M2H_MX_V31, M2H_MX_V31_Config


def build_model(cfg: M2H_MX_V31_Config) -> DINO_M2H_MX_V31:
    """Instantiate the semseg+depth-only M2H-MX v3.1 model."""
    return DINO_M2H_MX_V31(cfg=cfg, num_seg_classes=cfg.num_seg_classes)


__all__ = ["build_model", "DINO_M2H_MX_V31", "M2H_MX_V31_Config"]
