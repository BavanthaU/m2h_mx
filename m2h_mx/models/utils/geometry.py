"""Geometric helpers for metric-aware training."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Iterable

Tensor = torch.Tensor


def _to_matrix(K: Tensor) -> Tensor:
    """Convert [B,4] formatted intrinsics into [B,3,3] matrices."""
    if K.dim() == 1 and K.numel() == 4:
        K = K.unsqueeze(0)
    if K.dim() == 2 and K.size(-1) == 4:
        fx, fy, cx, cy = K.unbind(dim=-1)
        ones = torch.ones_like(fx)
        zeros = torch.zeros_like(fx)
        row1 = torch.stack((fx, zeros, cx), dim=-1)
        row2 = torch.stack((zeros, fy, cy), dim=-1)
        row3 = torch.stack((zeros, zeros, ones), dim=-1)
        return torch.stack((row1, row2, row3), dim=-2)
    if K.dim() == 3 and K.size(-1) == 3:
        return K
    raise ValueError(f"Unsupported intrinsic shape: {tuple(K.shape)}")


def _grid_coordinates(height: int, width: int, device) -> tuple[Tensor, Tensor]:
    ys = torch.linspace(0, height - 1, height, device=device)
    xs = torch.linspace(0, width - 1, width, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_x, grid_y


def _sampling_grid(K_src: Tensor, K_dst: Tensor, height: int, width: int) -> Tensor:
    K_src = _to_matrix(K_src)
    K_dst = _to_matrix(K_dst)
    B = K_src.shape[0]
    device = K_src.device
    grid_x, grid_y = _grid_coordinates(height, width, device)
    grid_x = grid_x.unsqueeze(0).expand(B, -1, -1)
    grid_y = grid_y.unsqueeze(0).expand(B, -1, -1)

    fx_d, fy_d = K_dst[:, 0, 0], K_dst[:, 1, 1]
    cx_d, cy_d = K_dst[:, 0, 2], K_dst[:, 1, 2]

    fx_s, fy_s = K_src[:, 0, 0], K_src[:, 1, 1]
    cx_s, cy_s = K_src[:, 0, 2], K_src[:, 1, 2]

    x_norm = (grid_x - cx_d[:, None, None]) / fx_d[:, None, None]
    y_norm = (grid_y - cy_d[:, None, None]) / fy_d[:, None, None]

    u_src = fx_s[:, None, None] * x_norm + cx_s[:, None, None]
    v_src = fy_s[:, None, None] * y_norm + cy_s[:, None, None]

    u_src = (u_src / max(width - 1, 1)) * 2.0 - 1.0
    v_src = (v_src / max(height - 1, 1)) * 2.0 - 1.0

    return torch.stack((u_src, v_src), dim=-1)


def warp_image(image: Tensor, K_src: Tensor, K_dst: Tensor, mode: str = "bilinear") -> Tensor:
    """Warp images from the source camera intrinsics into the canonical camera."""
    B, _, H, W = image.shape
    grid = _sampling_grid(K_src, K_dst, H, W)
    return F.grid_sample(image, grid, mode=mode, padding_mode="border", align_corners=True)


def warp_depth(depth: Tensor, K_src: Tensor, K_dst: Tensor, mode: str = "bilinear") -> Tensor:
    """Warp depth maps (assumed to encode metric Z) between camera intrinsics."""
    B, _, H, W = depth.shape
    grid = _sampling_grid(K_src, K_dst, H, W)
    return F.grid_sample(depth, grid, mode=mode, padding_mode="border", align_corners=True)


def decanonicalize_depth(depth_canonical: Tensor, K_original: Tensor, K_canonical: Tensor) -> Tensor:
    """Map canonical depth predictions back to the original camera intrinsics."""
    return warp_depth(depth_canonical, K_canonical, K_original)


def unproject_depth_to_points(depth_map: Tensor, K: Tensor) -> Tensor:
    """Convert a depth map into 3D points in camera space."""
    K = _to_matrix(K)
    B, _, H, W = depth_map.shape
    depth = depth_map.squeeze(1)
    grid_x, grid_y = _grid_coordinates(H, W, depth_map.device)
    grid_x = grid_x.unsqueeze(0).expand(B, -1, -1)
    grid_y = grid_y.unsqueeze(0).expand(B, -1, -1)
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    cx, cy = K[:, 0, 2], K[:, 1, 2]
    x = (grid_x - cx[:, None, None]) / fx[:, None, None]
    y = (grid_y - cy[:, None, None]) / fy[:, None, None]
    X = depth * x
    Y = depth * y
    Z = depth
    return torch.stack((X, Y, Z), dim=1)


def pseudo_normals_from_depth(depth_map: Tensor, K: Tensor) -> Tensor:
    """Approximate normals by differentiating the unprojected point cloud."""
    pts = unproject_depth_to_points(depth_map, K)
    grad_x = pts[:, :, :, 1:] - pts[:, :, :, :-1]
    grad_y = pts[:, :, 1:, :] - pts[:, :, :-1, :]
    grad_x = F.pad(grad_x, (0, 1, 0, 0))
    grad_y = F.pad(grad_y, (0, 0, 0, 1))
    normals = torch.cross(grad_x, grad_y, dim=1)
    normals = F.normalize(normals + 1e-6, dim=1)
    return normals


def depth_to_normals(depth_map: Tensor, intrinsics: Tensor) -> Tensor:
    """Wrapper to compute normals from depth; handles intrinsics shape."""
    K = _to_matrix(intrinsics)
    return pseudo_normals_from_depth(depth_map, K)


def backproject_depth_gpu(depth: Tensor, K: Tensor) -> Tensor:
    """Backproject depth map to 3D points using intrinsics vector [fx,fy,cx,cy]."""
    B, _, H, W = depth.shape
    device = depth.device
    if K.dim() == 2 and K.size(-1) == 4:
        fx, fy, cx, cy = K.unbind(dim=-1)
    elif K.dim() == 1 and K.numel() == 4:
        fx, fy, cx, cy = K
        fx = fx.view(1)
        fy = fy.view(1)
        cx = cx.view(1)
        cy = cy.view(1)
    else:
        mat = _to_matrix(K)
        fx = mat[:, 0, 0]
        fy = mat[:, 1, 1]
        cx = mat[:, 0, 2]
        cy = mat[:, 1, 2]
    u = torch.arange(W, device=device, dtype=depth.dtype)
    v = torch.arange(H, device=device, dtype=depth.dtype)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uu = uu.unsqueeze(0).expand(B, -1, -1)
    vv = vv.unsqueeze(0).expand(B, -1, -1)
    z = depth.squeeze(1)
    x = (uu - cx.view(B, 1, 1)) * z / fx.view(B, 1, 1)
    y = (vv - cy.view(B, 1, 1)) * z / fy.view(B, 1, 1)
    return torch.stack([x, y, z], dim=1)


def semantic_edge_map_from_logits(logits: Tensor) -> Tensor:
    """Generate a pseudo edge map from semantic logits via argmax gradients."""
    with torch.no_grad():
        hard = torch.argmax(logits, dim=1, keepdim=True).float()
        gx = torch.abs(hard[:, :, :, 1:] - hard[:, :, :, :-1])
        gy = torch.abs(hard[:, :, 1:, :] - hard[:, :, :-1, :])
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = F.pad(gy, (0, 0, 0, 1))
        edge = torch.clamp(gx + gy, 0, 1)
    return edge
