from __future__ import annotations

from .model import DINO_M2H_MX_V3, M2H_MX_V3_Config


def build_model(cfg: M2H_MX_V3_Config) -> DINO_M2H_MX_V3:
    """Instantiate the register-aware M2H-MX v3 model."""
    return DINO_M2H_MX_V3(cfg=cfg, num_seg_classes=cfg.num_seg_classes)
