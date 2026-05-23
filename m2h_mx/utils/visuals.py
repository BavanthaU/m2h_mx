"""Utilities for turning tensors into visualization-friendly arrays."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from m2h_mx.configs import DatasetConfig


def _denormalize_image(image: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    img = image.detach().cpu().float().numpy()
    mean_arr = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.array(std, dtype=np.float32).reshape(3, 1, 1)
    img = (img * std_arr) + mean_arr
    img = np.clip(img, 0.0, 1.0)
    img = np.transpose(img, (1, 2, 0))
    return (img * 255.0).astype(np.uint8)


def _pascal_palette(num_classes: int) -> np.ndarray:
    palette = np.zeros((num_classes, 3), dtype=np.uint8)
    for j in range(num_classes):
        lab = j
        for i in range(8):
            palette[j, 0] |= (((lab >> 0) & 1) << (7 - i))
            palette[j, 1] |= (((lab >> 1) & 1) << (7 - i))
            palette[j, 2] |= (((lab >> 2) & 1) << (7 - i))
            lab >>= 3
    return palette


def _colorize_semseg(mask: np.ndarray, num_classes: int) -> np.ndarray:
    mask = mask.astype(np.int64)
    palette = _pascal_palette(max(num_classes, mask.max() + 1))
    colored = palette[mask % len(palette)]
    return colored.astype(np.uint8)


def _colorize_depth(depth: np.ndarray, min_depth: float | None, max_depth: float | None) -> np.ndarray:
    if min_depth is None or max_depth is None:
        finite = depth[np.isfinite(depth)]
        if finite.size > 0:
            min_depth = float(finite.min())
            max_depth = float(finite.max())
        else:
            min_depth = 0.0
            max_depth = 1.0
    norm = (depth - min_depth) / max(max_depth - min_depth, 1e-8)
    norm = np.clip(norm, 0.0, 1.0)
    cmap = np.stack([norm, np.sqrt(norm), 1.0 - norm], axis=-1)
    return (cmap * 255.0).astype(np.uint8)


def _colorize_normals(normals: np.ndarray) -> np.ndarray:
    norm = (normals + 1.0) * 0.5
    norm = np.clip(norm, 0.0, 1.0)
    norm = np.transpose(norm, (1, 2, 0))
    return (norm * 255.0).astype(np.uint8)


def _colorize_edge(edge: np.ndarray) -> np.ndarray:
    edge = np.clip(edge, 0.0, 1.0)
    edge = (edge * 255.0).astype(np.uint8)
    return np.repeat(edge[..., None], 3, axis=-1)


def _colorize_plane(mask: np.ndarray) -> np.ndarray:
    ids = np.unique(mask)
    if ids.size == 0:
        return np.zeros((*mask.shape, 3), dtype=np.uint8)
    palette = _pascal_palette(int(ids.max() + 2))
    colored = palette[mask % len(palette)]
    return colored.astype(np.uint8)


def _colorize_plane_params(params: np.ndarray) -> np.ndarray:
    # params: HxWx3
    _min = params.min()
    _max = params.max()
    norm = (params - _min) / (_max - _min + 1e-6)
    norm = np.clip(norm, 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def _match_size(tensor: torch.Tensor | None, target_hw: tuple[int, int], mode: str = "bilinear") -> torch.Tensor | None:
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return tensor
    if tensor.shape[-2:] == target_hw:
        return tensor
    view = tensor
    added_dims = 0
    if view.ndim == 2:
        view = view.unsqueeze(0).unsqueeze(0)
        added_dims = 2
    elif view.ndim == 3:
        view = view.unsqueeze(0)
        added_dims = 1
    mode_used = mode
    align = None
    if mode == "bilinear":
        align = False
    resized = F.interpolate(view, size=target_hw, mode=mode_used, align_corners=align)
    if added_dims == 2:
        return resized.squeeze(0).squeeze(0)
    if added_dims == 1:
        return resized.squeeze(0)
    return resized


def prepare_visuals(
    images, outputs, targets, dataset_cfg, task_names, max_visuals=None
):
    """Prepare visuals for logging.

    Supports two input shapes:
      - Per-sample iterables: images, outputs, targets are iterables of per-sample dicts
      - Batched dicts: outputs and targets are dicts mapping task -> Tensor with batch dim

    max_visuals (optional) limits how many samples are returned.
    """
    mean = dataset_cfg.normalization["mean"]
    std = dataset_cfg.normalization["std"]
    visuals = []

    # Helper to build one sample given sample-level tensors/arrays
    def _add_sample_from_tensors(img_tensor, out_dict, tgt_dict):
        if img_tensor is None:
            return
        target_hw = (img_tensor.shape[1], img_tensor.shape[2])
        sample = {"rgb": _denormalize_image(img_tensor, mean, std)}
        vis_min = (
            dataset_cfg.visual_min_depth
            if getattr(dataset_cfg, "visual_min_depth", None) is not None
            else dataset_cfg.min_depth
        )
        vis_max = (
            dataset_cfg.visual_max_depth
            if getattr(dataset_cfg, "visual_max_depth", None) is not None
            else dataset_cfg.max_depth
        )
        for task in task_names:
            if out_dict is not None and task in out_dict and out_dict[task] is not None:
                out_t = out_dict[task]
                # out_t expected to be a tensor for this sample (C,H,W) or (1,H,W)
                if isinstance(out_t, torch.Tensor):
                    if out_t.ndim == 4:  # accidental batched tensor (B,C,H,W) shouldn't happen here
                        out_t = out_t[0]
                if isinstance(out_t, torch.Tensor):
                    resize_mode = "bilinear" if task != "semseg" else "bilinear"
                    out_t = _match_size(out_t, target_hw, mode=resize_mode)
                if task == "semseg":
                    pred_mask = torch.argmax(out_t, dim=0).detach().cpu().numpy()
                    sample["semseg_pred"] = _colorize_semseg(pred_mask, dataset_cfg.num_classes)
                elif task == "depth":
                    depth_map = out_t.detach().cpu().squeeze().numpy()
                    sample["depth_pred"] = _colorize_depth(depth_map, vis_min, vis_max)
                elif task == "normals":
                    normals = out_t.detach().cpu().numpy()
                    sample["normals_pred"] = _colorize_normals(normals)
                elif task == "edge":
                    edge = torch.sigmoid(out_t).detach().cpu().squeeze().numpy()
                    sample["edge_pred"] = _colorize_edge(edge)
            if tgt_dict is not None and task in tgt_dict and tgt_dict[task] is not None:
                tgt_t = tgt_dict[task]
                if isinstance(tgt_t, torch.Tensor) and tgt_t.ndim == 4:
                    tgt_t = tgt_t[0]
                if isinstance(tgt_t, torch.Tensor):
                    mode = "nearest" if task == "semseg" else "bilinear"
                    tgt_t = _match_size(tgt_t, target_hw, mode=mode)
                if task == "semseg":
                    gt_mask = tgt_t.detach().cpu().squeeze().numpy()
                    sample["semseg_gt"] = _colorize_semseg(gt_mask, dataset_cfg.num_classes)
                elif task == "depth":
                    depth_gt = tgt_t.detach().cpu().squeeze().numpy()
                    sample["depth_gt"] = _colorize_depth(depth_gt, vis_min, vis_max)
                elif task == "normals":
                    normals_gt = tgt_t.detach().cpu().numpy()
                    sample["normals_gt"] = _colorize_normals(normals_gt)
                elif task == "edge":
                    edge_gt = tgt_t.detach().cpu().squeeze().numpy()
                    sample["edge_gt"] = _colorize_edge(edge_gt)
        # Also capture plane outputs even though task_names may only include "plane"
        if out_dict is not None:
            pm = out_dict.get("plane_mask")
            if pm is not None:
                pm = _match_size(pm, target_hw, mode="nearest")
                pm_np = pm.detach().cpu().squeeze().numpy()
                if pm_np.dtype != np.int64:
                    pm_np = (pm_np > 0.5).astype(np.int64)
                sample["plane_pred"] = _colorize_plane(pm_np)
            pp = out_dict.get("plane_params")
            if pp is not None:
                pp = _match_size(pp, target_hw, mode="bilinear")
                pp_np = pp.detach().cpu().permute(1, 2, 0).numpy()
                sample["plane_params_pred"] = _colorize_plane_params(pp_np)
            # Visualize per-query plane masks as multi-color composite (argmax over queries).
            pqm = out_dict.get("plane_query_masks")
            if pqm is not None:
                pqm = _match_size(pqm, target_hw, mode="nearest")
                pqm_np = pqm.detach().cpu().squeeze(0).numpy()  # (K,H,W) if batch squeezed later
                if pqm_np.ndim == 3:  # (K,H,W)
                    pred_ids = pqm_np.argmax(axis=0).astype(np.int64)
                    sample["plane_query_pred"] = _colorize_plane(pred_ids)
        if tgt_dict is not None:
            pm_gt = tgt_dict.get("plane_mask")
            if pm_gt is not None:
                pm_gt = _match_size(pm_gt, target_hw, mode="nearest")
                plane_gt = pm_gt.detach().cpu().squeeze().numpy()
                sample["plane_gt"] = _colorize_plane(plane_gt)
            pp_gt = tgt_dict.get("plane_params")
            if pp_gt is not None:
                pp_gt = _match_size(pp_gt, target_hw, mode="bilinear")
                params_gt = pp_gt.detach().cpu().permute(1, 2, 0).numpy()
                sample["plane_params_gt"] = _colorize_plane_params(params_gt)
        if out_dict is not None:
            if "depth_pmax" in out_dict and out_dict["depth_pmax"] is not None:
                pmax = _match_size(out_dict["depth_pmax"], target_hw, mode="bilinear")
                arr = pmax.detach().cpu().squeeze().numpy()
                sample["depth_pmax"] = _colorize_edge(arr)
            if "depth_bin_idx" in out_dict and out_dict["depth_bin_idx"] is not None:
                bins = _match_size(out_dict["depth_bin_idx"], target_hw, mode="nearest")
                arr = bins.detach().cpu().squeeze().numpy().astype(np.int32)
                num_bins = max(int(arr.max()) + 1, 2)
                sample["depth_bin_idx"] = _colorize_semseg(arr, num_bins)
            if "normal_kappa" in out_dict and out_dict["normal_kappa"] is not None:
                kappa = _match_size(out_dict["normal_kappa"], target_hw, mode="bilinear")
                arr = kappa.detach().cpu().squeeze().numpy()
                norm = arr / (arr.max() + 1e-6)
                sample["normal_kappa"] = _colorize_edge(norm)
        visuals.append(sample)

    # Case A: outputs is a dict of batched tensors
    if isinstance(outputs, dict):
        if not outputs:
            return visuals
        first_val = next((value for value in outputs.values() if value is not None), None)
        if first_val is None:
            return visuals
        if isinstance(first_val, torch.Tensor):
            batch_size = first_val.shape[0]
        else:
            batch_size = len(first_val)
        limit = int(max_visuals) if max_visuals is not None else batch_size
        for i in range(min(batch_size, limit)):
            img_tensor = images[i] if hasattr(images, "__getitem__") else None
            # build per-sample dicts by indexing batch tensors
            out_sample = {k: (v[i] if isinstance(v, torch.Tensor) or isinstance(v, (list, tuple)) else None) for k, v in outputs.items()}
            tgt_sample = {k: (v[i] if isinstance(v, torch.Tensor) or isinstance(v, (list, tuple)) else None) for k, v in targets.items()} if targets is not None else {}
            _add_sample_from_tensors(img_tensor, out_sample, tgt_sample)

    else:
        # Case B: images, outputs, targets are iterables of per-sample entries
        for idx, (img, out, tgt) in enumerate(zip(images, outputs, targets)):
            if max_visuals is not None and idx >= int(max_visuals):
                break
            _add_sample_from_tensors(img, out, tgt)

    return visuals


def build_visual_panel(sample: Dict[str, np.ndarray]) -> np.ndarray | None:
    # Target size anchor
    def _first_image():
        for v in sample.values():
            if isinstance(v, np.ndarray):
                return v.shape[:2]
        return (256, 256)

    target_h, target_w = _first_image()

    def _get_img(key: str):
        img = sample.get(key)
        if img is None or not isinstance(img, np.ndarray):
            return np.zeros((target_h, target_w, 3), dtype=np.uint8)
        # Normalize shape to HxWx3
        img = np.squeeze(img)
        if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[2] not in (3, 4):
            # Likely CHW -> convert to HWC
            img = np.transpose(img, (1, 2, 0))
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=-1)
        if img.ndim != 3 or img.shape[2] not in (1, 3, 4):
            return np.zeros((target_h, target_w, 3), dtype=np.uint8)
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        elif img.shape[2] == 4:
            img = img[..., :3]
        # Safe uint8 conversion
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        if h != target_h:
            scale = target_h / float(h)
            new_w = int(w * scale)
            img = np.array(Image.fromarray(img).resize((new_w, target_h)))
        return img

    def _pad_to_width(img: np.ndarray, width: int):
        if img.shape[1] == width:
            return img
        pad = width - img.shape[1]
        return np.pad(img, ((0, 0), (0, pad), (0, 0)), mode="constant", constant_values=0)

    # Define rows with fixed pairs (pred, gt)
    row1_keys = [("rgb", None), ("depth_pred", "depth_gt"), ("semseg_pred", "semseg_gt")]
    row2_keys = [("normals_pred", "normals_gt"), ("edge_pred", "edge_gt"), ("plane_pred", "plane_gt")]

    def _build_row(pairs):
        tiles = []
        for pred_key, gt_key in pairs:
            pred_img = _get_img(pred_key)
            if gt_key is not None:
                gt_img = _get_img(gt_key)
                # pad to same width
                width = max(pred_img.shape[1], gt_img.shape[1])
                pred_img = _pad_to_width(pred_img, width)
                gt_img = _pad_to_width(gt_img, width)
                tiles.append(np.concatenate([pred_img, gt_img], axis=0))
            else:
                tiles.append(pred_img)
        # Normalize heights in row
        max_h = max(t.shape[0] for t in tiles)
        norm_tiles = []
        for t in tiles:
            if t.shape[0] != max_h:
                scale = max_h / float(t.shape[0])
                new_w = int(t.shape[1] * scale)
                t = np.array(Image.fromarray(t).resize((new_w, max_h)))
            norm_tiles.append(t)
        return np.concatenate(norm_tiles, axis=1)

    row1 = _build_row(row1_keys)
    row2 = _build_row(row2_keys)
    width = max(row1.shape[1], row2.shape[1])
    row1 = _pad_to_width(row1, width)
    row2 = _pad_to_width(row2, width)
    return np.concatenate([row1, row2], axis=0)


__all__ = ["prepare_visuals", "build_visual_panel"]
