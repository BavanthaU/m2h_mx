"""Geometry-gated temporal helpers (pose-aware but pose-skeptical)."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _axis_angle_to_matrix(rot_vec: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle to rotation matrix (batch)."""
    theta = torch.linalg.norm(rot_vec, dim=-1, keepdim=True).clamp(min=1e-8)
    k = rot_vec / theta
    kx, ky, kz = k.unbind(-1)
    zero = torch.zeros_like(kx)
    K = torch.stack(
        [
            zero, -kz, ky,
            kz, zero, -kx,
            -ky, kx, zero,
        ],
        dim=-1,
    ).view(-1, 3, 3)
    eye = torch.eye(3, device=rot_vec.device, dtype=rot_vec.dtype).unsqueeze(0).expand_as(K)
    sin_theta = torch.sin(theta).view(-1, 1, 1)
    cos_theta = torch.cos(theta).view(-1, 1, 1)
    return eye + sin_theta * K + (1.0 - cos_theta) * torch.bmm(K, K)


def invert_se3(pose: torch.Tensor) -> torch.Tensor:
    """Invert a batch of 4x4 SE3 poses."""
    R = pose[:, :3, :3]
    t = pose[:, :3, 3:4]
    R_inv = R.transpose(1, 2)
    t_inv = -torch.bmm(R_inv, t)
    eye = torch.eye(4, device=pose.device, dtype=pose.dtype).unsqueeze(0).repeat(pose.size(0), 1, 1)
    eye[:, :3, :3] = R_inv
    eye[:, :3, 3:4] = t_inv
    return eye


def apply_se3_noise(pose: torch.Tensor, rot_std_deg: float, trans_std: float) -> torch.Tensor:
    """Apply small SE3 noise to a pose."""
    if rot_std_deg <= 0 and trans_std <= 0:
        return pose
    B = pose.size(0)
    device = pose.device
    dtype = pose.dtype
    rot_noise = torch.randn(B, 3, device=device, dtype=dtype) * (rot_std_deg * math.pi / 180.0)
    R_noise = _axis_angle_to_matrix(rot_noise)
    noisy = pose.clone()
    R_orig = pose[:, :3, :3]
    t_orig = pose[:, :3, 3:4]
    noisy[:, :3, :3] = torch.bmm(R_noise, R_orig)
    noisy[:, :3, 3:4] = torch.bmm(R_noise, t_orig) + trans_std * torch.randn_like(t_orig)
    return noisy


def scale_intrinsics(intr: torch.Tensor, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> torch.Tensor:
    """Scale intrinsics from src_hw (H,W) to dst_hw (H,W)."""
    if intr is None:
        return None
    sh, sw = src_hw
    dh, dw = dst_hw
    sx = float(dw) / float(sw)
    sy = float(dh) / float(sh)
    return torch.stack(
        [
            intr[:, 0] * sx,
            intr[:, 1] * sy,
            intr[:, 2] * sx,
            intr[:, 3] * sy,
        ],
        dim=1,
    )


def _build_sampling_grid(
    depth_tgt: torch.Tensor,
    intr_tgt: torch.Tensor,
    pose_tgt: torch.Tensor,
    intr_src: torch.Tensor,
    pose_src: torch.Tensor,
    src_size: Tuple[int, int],
):
    """Return grid (target -> source), projected z in source frame, and validity mask."""
    B, _, H, W = depth_tgt.shape
    device = depth_tgt.device
    dtype = depth_tgt.dtype
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    fx_t = intr_tgt[:, 0].view(B, 1, 1)
    fy_t = intr_tgt[:, 1].view(B, 1, 1)
    cx_t = intr_tgt[:, 2].view(B, 1, 1)
    cy_t = intr_tgt[:, 3].view(B, 1, 1)
    z = depth_tgt.squeeze(1)
    x = (xx.unsqueeze(0) - cx_t) / fx_t
    y = (yy.unsqueeze(0) - cy_t) / fy_t
    pts_t = torch.stack([x * z, y * z, z, torch.ones_like(z)], dim=1).view(B, 4, -1)

    rel = torch.bmm(invert_se3(pose_src), pose_tgt)
    pts_src = torch.bmm(rel, pts_t)
    xs = pts_src[:, 0]
    ys = pts_src[:, 1]
    zs = pts_src[:, 2].clamp_min(1e-4)

    fx_s = intr_src[:, 0].view(B, 1)
    fy_s = intr_src[:, 1].view(B, 1)
    cx_s = intr_src[:, 2].view(B, 1)
    cy_s = intr_src[:, 3].view(B, 1)
    u = xs / zs * fx_s + cx_s
    v = ys / zs * fy_s + cy_s
    u = u.view(B, H, W)
    v = v.view(B, H, W)
    zs_view = zs.view(B, H, W)

    src_h, src_w = src_size
    norm_u = (u / max(src_w - 1, 1)) * 2.0 - 1.0
    norm_v = (v / max(src_h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([norm_u, norm_v], dim=-1)
    valid = (
        (norm_u >= -1.0)
        & (norm_u <= 1.0)
        & (norm_v >= -1.0)
        & (norm_v <= 1.0)
        & (zs_view > 0)
        & (z > 0)
    )
    return grid, zs_view.unsqueeze(1), valid.unsqueeze(1)


def temporal_kl_loss(
    logits_src: torch.Tensor,
    logits_tgt: torch.Tensor,
    depth_src: torch.Tensor,
    depth_tgt: torch.Tensor,
    intr_src: torch.Tensor,
    intr_tgt: torch.Tensor,
    pose_src: torch.Tensor,
    pose_tgt: torch.Tensor,
    *,
    src_image_hw: Tuple[int, int],
    tgt_image_hw: Tuple[int, int],
    weight: float,
    tau_base: float,
    tau_slope: float,
    min_ratio: float,
    weak_ratio: float,
    pose_noise_rot: float = 0.0,
    pose_noise_trans: float = 0.0,
) -> Tuple[torch.Tensor | None, Dict[str, float]]:
    """Compute geometry-gated temporal KL from src -> tgt view."""
    if (
        weight <= 0
        or logits_src is None
        or logits_tgt is None
        or depth_src is None
        or depth_tgt is None
        or intr_src is None
        or intr_tgt is None
        or pose_src is None
        or pose_tgt is None
    ):
        return None, {}

    B = logits_src.shape[0]
    tgt_h, tgt_w = logits_tgt.shape[-2:]
    src_h, src_w = logits_src.shape[-2:]
    depth_tgt_rs = F.interpolate(depth_tgt, size=(tgt_h, tgt_w), mode="nearest")
    depth_src_rs = F.interpolate(depth_src, size=(src_h, src_w), mode="nearest")
    intr_tgt_scaled = scale_intrinsics(intr_tgt, tgt_image_hw, (tgt_h, tgt_w))
    intr_src_scaled = scale_intrinsics(intr_src, src_image_hw, (src_h, src_w))

    pose_src_use = apply_se3_noise(pose_src, pose_noise_rot, pose_noise_trans)
    pose_tgt_use = apply_se3_noise(pose_tgt, pose_noise_rot, pose_noise_trans)

    grid, z_src, valid_mask = _build_sampling_grid(
        depth_tgt_rs, intr_tgt_scaled, pose_tgt_use, intr_src_scaled, pose_src_use, (src_h, src_w)
    )
    depth_src_sample = F.grid_sample(
        depth_src_rs, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    tau = tau_base + tau_slope * depth_tgt_rs
    stable_mask = valid_mask & (depth_src_sample > 0) & (torch.abs(depth_src_sample - z_src) < tau)

    valid_pixels = valid_mask.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    stable_pixels = stable_mask.float().sum(dim=(1, 2, 3))
    stable_ratio = stable_pixels / valid_pixels
    pair_weights = torch.where(
        stable_ratio >= weak_ratio,
        torch.ones_like(stable_ratio),
        torch.where(stable_ratio >= min_ratio, torch.full_like(stable_ratio, 0.5), torch.zeros_like(stable_ratio)),
    )
    if torch.all(pair_weights <= 0):
        return None, {"stable_ratio_mean": stable_ratio.mean().item()}

    warped_logits = F.grid_sample(
        logits_src, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    log_prob_src = F.log_softmax(warped_logits, dim=1)
    prob_tgt = F.softmax(logits_tgt, dim=1)
    kl_map = F.kl_div(log_prob_src, prob_tgt, reduction="none").sum(dim=1, keepdim=True)

    denom = stable_mask.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    per_sample = (kl_map * stable_mask.float()).sum(dim=(1, 2, 3)) / denom
    weighted = (per_sample * pair_weights).sum() / pair_weights.sum().clamp_min(1.0)
    loss = weighted * weight

    stats = {
        "stable_ratio_mean": stable_ratio.mean().item(),
        "stable_pixels_mean": stable_pixels.mean().item(),
        "valid_pixels_mean": valid_pixels.mean().item(),
        "pair_weight_mean": pair_weights.mean().item(),
    }
    return loss, stats


def temporal_flow_kl_loss(
    logits_src: torch.Tensor,
    logits_tgt: torch.Tensor,
    feat_src: torch.Tensor,
    feat_tgt: torch.Tensor,
    aligner,
    *,
    weight: float,
    min_ratio: float = 0.0,
    aligner_downscale: float = 1.0,
    bidirectional: bool = False,
    feat_l1_weight: float = 0.0,
    mask_entropy_weight: float = 0.0,
) -> Tuple[torch.Tensor | None, Dict[str, float]]:
    """Temporal KL using learned flow+mask from features (pose-free)."""
    if weight <= 0 or logits_src is None or logits_tgt is None or feat_src is None or feat_tgt is None:
        return None, {}
    B, C, H, W = logits_tgt.shape
    scale = float(aligner_downscale) if aligner_downscale > 0 else 1.0
    h_small, w_small = H, W
    if scale < 0.999:
        h_small = max(8, int(round(H * scale)))
        w_small = max(8, int(round(W * scale)))

    def _resize(tensor: torch.Tensor) -> torch.Tensor:
        if tensor is None or (tensor.shape[-2:] == (h_small, w_small)):
            return tensor
        return F.interpolate(tensor, size=(h_small, w_small), mode="bilinear", align_corners=False)

    feat_src_s = _resize(feat_src)
    feat_tgt_s = _resize(feat_tgt)
    logits_src_s = _resize(logits_src)
    logits_tgt_s = _resize(logits_tgt)

    def _direction(logits_a, logits_b, feat_a, feat_b, tag: str):
        flow, mask = aligner(feat_a.detach(), feat_b.detach())
        mask = mask.clamp(0, 1)

        yy, xx = torch.meshgrid(
            torch.arange(h_small, device=flow.device, dtype=flow.dtype),
            torch.arange(w_small, device=flow.device, dtype=flow.dtype),
            indexing="ij",
        )
        grid_x = (xx.unsqueeze(0) + flow[:, 0]).clamp(min=0, max=w_small - 1)
        grid_y = (yy.unsqueeze(0) + flow[:, 1]).clamp(min=0, max=h_small - 1)
        norm_x = (grid_x / max(w_small - 1, 1)) * 2.0 - 1.0
        norm_y = (grid_y / max(h_small - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1)

        warped_logits = F.grid_sample(logits_a, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        log_prob_src = F.log_softmax(warped_logits, dim=1)
        prob_tgt = F.softmax(logits_b, dim=1)
        kl_map = F.kl_div(log_prob_src, prob_tgt, reduction="none").sum(dim=1, keepdim=True)

        coverage = mask.float().mean(dim=(1, 2, 3))
        stats_dir: Dict[str, float] = {f"stable_ratio_mean_{tag}": coverage.mean().item()}
        if torch.all(coverage < min_ratio):
            return None, stats_dir

        denom = mask.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
        per_sample = (kl_map * mask).sum(dim=(1, 2, 3)) / denom
        kl_value = per_sample.mean()
        loss_dir = kl_value
        stats_dir[f"kl_{tag}"] = kl_value.detach().item()

        if feat_l1_weight > 0:
            warped_feat = F.grid_sample(
                feat_a.detach(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )
            feat_l1 = (torch.abs(warped_feat - feat_b.detach()) * mask).sum(dim=(1, 2, 3)) / denom
            feat_l1_val = feat_l1.mean()
            loss_dir = loss_dir + feat_l1_val * feat_l1_weight
            stats_dir[f"feat_l1_{tag}"] = feat_l1_val.detach().item()

        if mask_entropy_weight > 0:
            eps = 1e-6
            entropy = -(mask * (mask + eps).log() + (1 - mask) * (1 - mask + eps).log())
            entropy_loss = entropy.mean()
            loss_dir = loss_dir + entropy_loss * mask_entropy_weight
            stats_dir[f"mask_entropy_{tag}"] = entropy_loss.detach().item()

        return loss_dir, stats_dir

    results = []
    forward = _direction(logits_src_s, logits_tgt_s, feat_src_s, feat_tgt_s, "fwd")
    if forward[0] is not None:
        results.append(forward)
    if bidirectional:
        backward = _direction(logits_tgt_s, logits_src_s, feat_tgt_s, feat_src_s, "bwd")
        if backward[0] is not None:
            results.append(backward)

    if not results:
        avg_stable = forward[1].get("stable_ratio_mean_fwd", 0.0)
        return None, {"stable_ratio_mean": avg_stable}

    total = sum(res[0] for res in results) / float(len(results))
    stats: Dict[str, float] = {}
    stable_vals = []
    for _, stat in results:
        stable = [v for k, v in stat.items() if k.startswith("stable_ratio_mean")]
        stable_vals.extend(stable)
        stats.update(stat)
    if stable_vals:
        stats["stable_ratio_mean"] = float(sum(stable_vals) / len(stable_vals))

    return total * weight, stats


__all__ = [
    "temporal_kl_loss",
    "temporal_flow_kl_loss",
    "scale_intrinsics",
    "apply_se3_noise",
    "invert_se3",
]
