"""Thin wrappers re-exporting geometric helpers for losses and metric-aware heads."""
from m2h_mx.models.utils.geometry import (
    warp_image,
    warp_depth,
    decanonicalize_depth,
    semantic_edge_map_from_logits,
    depth_to_normals,
)

__all__ = [
    "warp_image",
    "warp_depth",
    "decanonicalize_depth",
    "semantic_edge_map_from_logits",
    "depth_to_normals",
]
