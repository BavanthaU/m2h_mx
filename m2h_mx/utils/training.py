"""Shared training routines."""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from m2h_mx.configs import DatasetConfig, TaskConfig
from m2h_mx.evaluation import PerformanceMeter
from .visuals import prepare_visuals
from m2h_mx.utils.temporal import temporal_kl_loss, temporal_flow_kl_loss

LOSS_KEY_ALIASES = {
    "semseg": "semantics",
    "edge": "edges",
}


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return _NullContext()

    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        device_type = device.type if device.type in {"cuda", "cpu"} else "cuda"
        return torch.amp.autocast(device_type=device_type, enabled=True)

    if device.type == "cuda":
        return torch.cuda.amp.autocast(enabled=True)

    return _NullContext()


EXTRA_TARGET_KEYS = ("depth_canonical", "depth_metric", "K_original", "K_canonical")
FULL_BATCH_KEYS = ("K_original", "K_canonical", "canonical_intrinsics")


def _prepare_batch(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    task_names: List[str],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    images = batch["image"].to(device, non_blocking=True)
    targets: Dict[str, torch.Tensor] = {}
    for task in task_names:
        if task not in batch:
            continue
        targets[task] = batch[task].to(device, non_blocking=True)
    # Plane supervision uses plane_mask/plane_params keys even though task_name is "plane"
    if "plane" in task_names:
        pm = batch.get("plane_mask")
        if pm is not None:
            targets["plane_mask"] = pm.to(device, non_blocking=True)
        pp = batch.get("plane_params")
        if pp is not None:
            targets["plane_params"] = pp.to(device, non_blocking=True)
    intrinsics = None
    intr = batch.get("intrinsics")
    if intr is not None:
        if isinstance(intr, dict):
            intrinsics = {
                key: tensor.to(device, non_blocking=True).view(-1)
                for key, tensor in intr.items()
            }
        elif torch.is_tensor(intr):
            if intr.dim() == 1:
                intr = intr.unsqueeze(0)
            if intr.size(-1) < 4:
                raise ValueError("Intrinsics tensor must have 4 values per sample (fx, fy, cx, cy).")
            keys = ("fx", "fy", "cx", "cy")
            intrinsics = {
                key: intr[:, idx].to(device, non_blocking=True).view(-1)
                for idx, key in enumerate(keys)
            }
        else:
            raise TypeError("Intrinsics must be a dict or tensor.")
    if intrinsics is not None:
        # Pack intrinsics into targets for models that need them
        fx = intrinsics["fx"].view(-1, 1)
        fy = intrinsics["fy"].view(-1, 1)
        cx = intrinsics["cx"].view(-1, 1)
        cy = intrinsics["cy"].view(-1, 1)
        targets["intrinsics"] = torch.cat([fx, fy, cx, cy], dim=1)
    for key in EXTRA_TARGET_KEYS:
        tensor = batch.get(key)
        if tensor is None:
            continue
        if isinstance(tensor, dict):
            continue
        if torch.is_tensor(tensor):
            targets[key] = tensor.to(device, non_blocking=True)
    return images, targets, intrinsics


def _synchronize_full_batch(
    batch: Dict[str, torch.Tensor],
    images: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    if not isinstance(batch, dict):
        return batch
    batch["image"] = images
    for key, value in targets.items():
        batch[key] = value
    for key in FULL_BATCH_KEYS:
        tensor = batch.get(key)
        if tensor is None:
            continue
        if torch.is_tensor(tensor):
            batch[key] = tensor.to(device, non_blocking=True)
    return batch


def _build_model_inputs(
    images: torch.Tensor,
    targets: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    payload: Dict[str, torch.Tensor] = {"images": images}
    sem = targets.get("semseg")
    if sem is not None:
        payload["sem"] = sem.squeeze(1).long() if sem.dim() == 4 else sem.long()
    if "depth" in targets:
        payload["depth"] = targets["depth"]
    if "normals" in targets:
        payload["normals"] = targets["normals"]
    if "edge" in targets:
        payload["edge"] = targets["edge"]
    if "intrinsics" in targets:
        payload["intrinsics"] = targets["intrinsics"]
    return payload


def _resize_outputs_for_eval(outputs: Dict[str, torch.Tensor], target_size: Tuple[int, int]) -> Dict[str, torch.Tensor]:
    if not target_size:
        return outputs
    resized: Dict[str, torch.Tensor] = {}
    for task, tensor in outputs.items():
        if not torch.is_tensor(tensor):
            resized[task] = tensor
            continue
        if tensor.dim() == 4 and tensor.shape[-2:] != tuple(target_size):
            mode = "nearest" if task in ("semseg", "plane_mask") else "bilinear"
            resized[task] = F.interpolate(
                tensor,
                size=tuple(target_size),
                mode=mode,
                align_corners=(mode == "bilinear"),
            )
        else:
            resized[task] = tensor
    return resized


def _compute_resize_dims(width: int, height: int, short_side: int) -> Tuple[int, int]:
    if short_side <= 0:
        return height, width
    min_side = min(height, width)
    if min_side == short_side:
        return height, width
    scale = short_side / float(min_side)
    new_h = int(round(height * scale / 32.0) * 32)
    new_w = int(round(width * scale / 32.0) * 32)
    return max(32, new_h), max(32, new_w)


def _resize_batch(
    images: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    short_side: int | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if not short_side:
        return images, targets
    _, _, h, w = images.shape
    new_h, new_w = _compute_resize_dims(w, h, short_side)
    if new_h == h and new_w == w:
        return images, targets
    images = F.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False)
    resized_targets: Dict[str, torch.Tensor] = {}
    for key, tensor in targets.items():
        if tensor is None:
            resized_targets[key] = tensor
            continue
        if not torch.is_tensor(tensor):
            resized_targets[key] = tensor
            continue
        mode = "bilinear"
        align_corners = False
        dtype = tensor.dtype
        if key == "semseg":
            mode = "nearest"
        elif key == "edge":
            align_corners = True
        view = tensor
        if tensor.dim() == 3:
            view = tensor.unsqueeze(1)
        view = view.float()
        valid_align_modes = {"linear", "bilinear", "bicubic", "trilinear"}
        use_align = mode in valid_align_modes
        resized = F.interpolate(
            view, 
            size=(new_h, new_w), 
            mode=mode, 
            align_corners=align_corners if use_align else None
        )
        if tensor.dim() == 3:
            resized = resized.squeeze(1)
        if dtype in (torch.int32, torch.int64):
            resized = resized.round().to(dtype)
        else:
            resized = resized.to(dtype)
        resized_targets[key] = resized
    return images, resized_targets


def _normalize_outputs(output, task_names: List[str]) -> Dict[str, torch.Tensor]:
    if isinstance(output, dict):
        normalized = {task: output[task] for task in task_names if task in output}
        if "plane" in task_names:
            if "plane_mask" in output:
                normalized["plane_mask"] = output["plane_mask"]
            if "plane_params" in output:
                normalized["plane_params"] = output["plane_params"]
        return normalized

    if isinstance(output, (tuple, list)):
        ordered = ["depth", "semseg", "normals", "edge"]
        mapped = {name: value for name, value in zip(ordered, output)}
        return {task: mapped[task] for task in task_names if task in mapped}

    raise ValueError("Model outputs must provide task predictions.")


def _extract_viz_tensors(outputs) -> Dict[str, torch.Tensor]:
    if not isinstance(outputs, dict):
        return {}
    viz: Dict[str, torch.Tensor] = {}
    sem = outputs.get("semantics")
    if isinstance(sem, dict) and "logits" in sem:
        viz["semseg"] = sem["logits"]
    depth = outputs.get("depth")
    if isinstance(depth, dict):
        if "mean" in depth:
            viz["depth"] = depth["mean"]
        bin_prob = depth.get("bin_prob")
        if bin_prob is not None:
            viz["depth_pmax"] = bin_prob.amax(dim=1, keepdim=True)
            viz["depth_bin_idx"] = torch.argmax(bin_prob, dim=1, keepdim=True).float()
    normals = outputs.get("normals")
    if isinstance(normals, dict):
        if "vec" in normals:
            viz["normals"] = normals["vec"]
        if "normal_kappa" in normals:
            viz["normal_kappa"] = normals["normal_kappa"]
    edges = outputs.get("edges")
    if isinstance(edges, dict) and "logits" in edges:
        viz["edge"] = edges["logits"]
    return viz


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    *,  # force keyword arguments after this
    task_names: List[str] | None = None,
    dataset_cfg: DatasetConfig | None = None,
    scaler: GradScaler | None = None,
    mixed_precision: bool = False,
    logger=None,
    log_interval: int = 10,
    log_visuals: bool = False,
    max_visuals: int | None = None,
    show_progress: bool = True,
    grad_clip: float | None = None,
    log_metrics_fn: Callable[[Dict[str, float], int], None] | None = None,
    log_visuals_fn: Callable[[List[dict], int], None] | None = None,
    global_step_base: int = 0,
    resize_short_side: int | None = None,
    ema=None,
    total_steps: int | None = None,
    disable_mixer_steps: int = 0,
    scheduler=None,
    scheduler_step_per_batch: bool = False,
    temporal_cfg: Dict[str, float] | None = None,
):
    """Train for one epoch.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        criterion: Loss function(s)
        optimizer: The optimizer
        device: Device to train on
        task_names: List of active tasks
        dataset_cfg: Dataset configuration
        scaler: Optional gradient scaler for mixed precision
        mixed_precision: Whether to use mixed precision training
        logger: Optional logger instance
        log_interval: How often to log
        log_visuals: Whether to generate visualizations
        max_visuals: Maximum number of visualizations to generate
        show_progress: Whether to show progress bar
        log_metrics_fn: Optional callback receiving (scalar_dict, global_step)
        log_visuals_fn: Optional callback receiving (visual_list, global_step)
        global_step_base: Offset applied to each batch index for logging
    """
    if not task_names:
        raise ValueError("train_one_epoch requires at least one active task.")

    model.train()
    running_loss = 0.0
    loss_sums: Dict[str, float] = {}
    sample_visuals = []
    model_ref = model.module if hasattr(model, "module") else model
    iterator = train_loader
    progress_bar = None
    if show_progress:
        # Use a minimal progress bar that updates less frequently for cleaner logs
        progress_bar = tqdm(
            train_loader, 
            desc="Train", 
            leave=False, 
            miniters=max(1, log_interval), # Update at the same frequency as logging
            mininterval=0)
        iterator = progress_bar
    expects_batch = getattr(model_ref, "expects_batch_dict", False)
    structured_outputs = bool(getattr(model_ref, "outputs_are_structured", False))
    formatter = getattr(model_ref, "format_outputs_for_tasks", None)
    uses_intrinsics = bool(getattr(model_ref, "uses_intrinsics", False))
    requires_full_batch = bool(getattr(model_ref, "requires_full_batch", False))
    requires_full_batch = bool(getattr(model_ref, "requires_full_batch", False))
    step_count = 0
    temporal_cfg = temporal_cfg or {}
    temporal_weight_base = float(temporal_cfg.get("weight", 0.0))
    warmup_frac = float(temporal_cfg.get("warmup_frac", 0.0))
    for step, batch in enumerate(iterator):
        current_global = global_step_base + step
        progress_frac = None
        if total_steps:
            progress_frac = current_global / max(1, total_steps)
            if hasattr(criterion, "set_progress"):
                criterion.set_progress(progress_frac)
        temporal_weight = temporal_weight_base
        if temporal_weight_base > 0 and warmup_frac > 0 and progress_frac is not None:
            temporal_weight = temporal_weight_base * min(1.0, progress_frac / max(warmup_frac, 1e-6))
        if temporal_cfg.get("temporal_only", False) and temporal_weight <= 0:
            continue
        if hasattr(model_ref, "set_training_control"):
            model_ref.set_training_control(disable_mixer=current_global < disable_mixer_steps)
        images, targets, batch_intrinsics = _prepare_batch(batch, device, task_names)
        if requires_full_batch:
            batch = _synchronize_full_batch(batch, images, targets, device)
        images, targets = _resize_batch(images, targets, resize_short_side)
        optimizer.zero_grad(set_to_none=True)
        if expects_batch:
            if requires_full_batch:
                forward_inputs = batch
            else:
                forward_inputs = _build_model_inputs(images, targets)
        else:
            forward_inputs = images
        aux_info = None
        with _autocast_context(device, mixed_precision):
            forward_kwargs = {}
            if batch_intrinsics is not None and uses_intrinsics and not requires_full_batch:
                forward_kwargs["intrinsics"] = batch_intrinsics
            raw_outputs = model(forward_inputs, **forward_kwargs)

            # Extract predictions from raw_outputs
            outputs = raw_outputs["pred"] if expects_batch else raw_outputs

            # Format outputs for metrics and visualization if needed
            if structured_outputs:
                if formatter is None:
                    raise RuntimeError(
                        "Model indicated structured outputs but 'format_outputs_for_tasks' is unavailable."
                    )
                metrics_outputs = formatter(outputs)
            else:
                metrics_outputs = _normalize_outputs(outputs, task_names)
            # Use normalized outputs for loss to support tuple outputs (e.g., legacy M2H)
            loss_inputs = metrics_outputs

            viz_outputs = _extract_viz_tensors(raw_outputs) if structured_outputs else metrics_outputs
            if structured_outputs and (not viz_outputs):
                # Some models mark outputs as structured but still return simple task dicts
                viz_outputs = metrics_outputs
            loss_dict = criterion(loss_inputs, targets, task_names) # Always call criterion for losses
            loss = loss_dict.get("total_balanced", loss_dict["total"])
            # Optional temporal KL (pose-free aligner if available, else geometry-gated)
            if temporal_weight > 0 and isinstance(batch, dict) and "pair" in batch:
                pair_batch = batch.get("pair") or {}
                pair_images, pair_targets, pair_intrinsics = _prepare_batch(pair_batch, device, task_names)
                if requires_full_batch:
                    pair_batch = _synchronize_full_batch(pair_batch, pair_images, pair_targets, device)
                pair_images, pair_targets = _resize_batch(pair_images, pair_targets, resize_short_side)
                if expects_batch:
                    pair_inputs = pair_batch if requires_full_batch else _build_model_inputs(pair_images, pair_targets)
                else:
                    pair_inputs = pair_images
                pair_kwargs = {}
                if pair_intrinsics is not None and uses_intrinsics and not requires_full_batch:
                    pair_kwargs["intrinsics"] = pair_intrinsics
                pair_raw_outputs = model(pair_inputs, **pair_kwargs)
                pair_outputs = pair_raw_outputs["pred"] if expects_batch else pair_raw_outputs
                if structured_outputs:
                    pair_metrics_outputs = formatter(pair_outputs)
                else:
                    pair_metrics_outputs = _normalize_outputs(pair_outputs, task_names)

                temporal_loss = None
                temporal_stats = {}
                feat_src = None
                feat_tgt = None
                if isinstance(raw_outputs, dict):
                    feat_src = raw_outputs.get("feat", {}).get("semseg") if isinstance(raw_outputs.get("feat"), dict) else None
                if isinstance(pair_raw_outputs, dict):
                    feat_tgt = pair_raw_outputs.get("feat", {}).get("semseg") if isinstance(pair_raw_outputs.get("feat"), dict) else None

                use_learned_align = bool(temporal_cfg.get("use_learned_align", False)) and hasattr(model_ref, "temporal_aligner")
                if use_learned_align and feat_src is not None and feat_tgt is not None:
                    temporal_loss, temporal_stats = temporal_flow_kl_loss(
                        logits_src=metrics_outputs.get("semseg"),
                        logits_tgt=pair_metrics_outputs.get("semseg"),
                        feat_src=feat_src,
                        feat_tgt=feat_tgt,
                        aligner=model_ref.temporal_aligner,
                        weight=temporal_weight,
                        min_ratio=float(temporal_cfg.get("min_ratio", 0.0)),
                        aligner_downscale=float(temporal_cfg.get("aligner_downscale", 0.5)),
                        bidirectional=bool(temporal_cfg.get("bidirectional", False)),
                        feat_l1_weight=float(temporal_cfg.get("feat_l1_weight", 0.0)),
                        mask_entropy_weight=float(temporal_cfg.get("mask_entropy_weight", 0.0)),
                    )
                if temporal_loss is None:
                    pose_src = batch.get("pose")
                    pose_tgt = pair_batch.get("pose") if isinstance(pair_batch, dict) else None
                    if torch.is_tensor(pose_src):
                        pose_src = pose_src.to(device, non_blocking=True).float()
                    if torch.is_tensor(pose_tgt):
                        pose_tgt = pose_tgt.to(device, non_blocking=True).float()
                    temporal_loss, temporal_stats = temporal_kl_loss(
                        logits_src=metrics_outputs.get("semseg"),
                        logits_tgt=pair_metrics_outputs.get("semseg"),
                        depth_src=targets.get("depth"),
                        depth_tgt=pair_targets.get("depth"),
                        intr_src=targets.get("intrinsics"),
                        intr_tgt=pair_targets.get("intrinsics"),
                        pose_src=pose_src,
                        pose_tgt=pose_tgt,
                        src_image_hw=images.shape[-2:],
                        tgt_image_hw=pair_images.shape[-2:],
                        weight=temporal_weight,
                        tau_base=float(temporal_cfg.get("tau_base", 0.03)),
                        tau_slope=float(temporal_cfg.get("tau_slope", 0.01)),
                        min_ratio=float(temporal_cfg.get("min_ratio", 0.0)),
                        weak_ratio=float(temporal_cfg.get("weak_ratio", 0.0)),
                        pose_noise_rot=float(temporal_cfg.get("pose_noise_rot", 0.0)),
                        pose_noise_trans=float(temporal_cfg.get("pose_noise_trans", 0.0)),
                    )
                if temporal_loss is not None:
                    if temporal_cfg.get("temporal_only", False):
                        loss = temporal_loss
                    else:
                        loss = loss + temporal_loss
                    loss_dict["temporal_kl"] = temporal_loss
                    loss_dict["total_with_temporal"] = loss
                    for key, val in temporal_stats.items():
                        loss_dict[f"temporal/{key}"] = val
                elif temporal_cfg.get("temporal_only", False):
                    # Skip this batch if temporal is required but not available
                    continue
            # NaN/Inf guard
            for key, val in loss_dict.items():
                if torch.is_tensor(val) and not torch.isfinite(val).all():
                    msg = f"[NaN/Inf] {key} loss = {val.detach().float().mean().item():.4f}"
                    if logger:
                        logger.error(msg)
                    else:
                        print(msg)
                    raise RuntimeError(f"Non-finite loss detected in {key}")
            if structured_outputs and isinstance(outputs, dict):
                aux_info = outputs.get("aux")
        
        grad_norm = None
        if scaler and mixed_precision:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                grad_norm = clip_grad_norm_(model.parameters(), grad_clip)
                if not torch.isfinite(grad_norm):
                    grad_norm = None
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                grad_norm = clip_grad_norm_(model.parameters(), grad_clip)
                if not torch.isfinite(grad_norm):
                    grad_norm = None
            optimizer.step()
        if scheduler is not None and scheduler_step_per_batch:
            scheduler.step()
        running_loss += loss.item()
        for key, value in loss_dict.items():
            # Handle both tensors and floats in the loss dictionary
            current_val = value.detach().item() if torch.is_tensor(value) else value
            loss_sums[key] = loss_sums.get(key, 0.0) + float(current_val)

        if logger and log_interval and (step + 1) % log_interval == 0:
            message = f"Train step {step + 1}/{len(train_loader)} - total: {loss.item():.4f}"
            for task_key in sorted(loss_dict.keys()):
                value = loss_dict[task_key]
                value = float(value.detach().item()) if torch.is_tensor(value) else float(value)
                message += f" {task_key}: {value:.4f}"
            balancer = getattr(criterion, "loss_balancer", None)
            if balancer is None and hasattr(criterion, "model"):
                balancer = getattr(criterion.model, "loss_balancer", None)
            if balancer is not None and hasattr(balancer, "log_vars"):
                with torch.no_grad():
                    log_var_names = sorted(task_names)
                    fallback_names = getattr(model_ref, "task_names", None)
                    if not log_var_names or len(log_var_names) < balancer.log_vars.numel():
                        if isinstance(fallback_names, list) and fallback_names:
                            log_var_names = sorted(fallback_names)
                        else:
                            log_var_names = [f"task{idx}" for idx in range(balancer.log_vars.numel())]
                    lv_pairs = []
                    for idx, task_name in enumerate(log_var_names):
                        if idx >= balancer.log_vars.numel():
                            break
                        lv_pairs.append(f"{task_name}={float(balancer.log_vars[idx].detach().item()):.4f}")
                if lv_pairs:
                    message += " | log_vars: " + ", ".join(lv_pairs)
            logger.info(message)
        if log_metrics_fn is not None:
            metrics_payload: Dict[str, float] = {
                "train/total": float(loss.detach().item()),
                "train/step_in_epoch": float(step + 1),
            }
            if progress_frac is not None:
                metrics_payload["train/progress_frac"] = float(progress_frac)
            if grad_norm is not None and torch.isfinite(torch.tensor(grad_norm)):
                metrics_payload["train/grad_norm"] = float(grad_norm)
            for key, value in loss_dict.items():
                metrics_payload[f"train/{key}"] = float(value.detach().item()) if torch.is_tensor(value) else float(value)
            balancer = getattr(criterion, "loss_balancer", None)
            if balancer is None and hasattr(criterion, "model"):
                balancer = getattr(criterion.model, "loss_balancer", None)
            if balancer is not None and hasattr(balancer, "log_vars"):
                with torch.no_grad():
                    log_var_names = sorted(task_names)
                    fallback_names = getattr(model_ref, "task_names", None)
                    if not log_var_names or len(log_var_names) < balancer.log_vars.numel():
                        if isinstance(fallback_names, list) and fallback_names:
                            log_var_names = sorted(fallback_names)
                        else:
                            log_var_names = [f"task{idx}" for idx in range(balancer.log_vars.numel())]
                    for idx, task_name in enumerate(log_var_names):
                        if idx >= balancer.log_vars.numel():
                            break
                        metrics_payload[f"train/balance/log_var_{task_name}"] = float(
                            balancer.log_vars[idx].detach().item()
                        )
            if aux_info:
                pruning_stats = aux_info.get("pruning_stats")
                if isinstance(pruning_stats, dict) and pruning_stats.get("enabled"):
                    keep = pruning_stats.get("keep_ratios", {})
                    for scale, ratio in keep.items():
                        metrics_payload[f"train/prune_keep_{scale}"] = float(ratio)
                kv_stats = aux_info.get("kv_stats")
                if isinstance(kv_stats, dict):
                    for scale, stat in kv_stats.items():
                        tokens = stat.get("tokens")
                        if tokens is not None:
                            metrics_payload[f"train/kv_tokens_{scale}"] = float(tokens)
                masks = aux_info.get("masks")
                if isinstance(masks, dict):
                    sem_mask = masks.get("semantics")
                    if sem_mask is not None:
                        probs = sem_mask.clamp_min(1e-6)
                        entropy = -(probs * probs.log()).sum(dim=1).mean()
                        metrics_payload["train/mask_entropy_sem"] = float(entropy.detach().item())
                # attention = aux_info.get("attention")
                # if isinstance(attention, dict):
                #     for task, attn_map in attention.items():
                #         if torch.is_tensor(attn_map) and attn_map.dim() >= 3:
                #             conc = attn_map.max(dim=-1)[0]
                #             layer_mean = conc.mean(dim=(0, 2))
                #             for layer_idx, value in enumerate(layer_mean):
                #                 metrics_payload[f"train/attn_conc_{task}_L{layer_idx}"] = float(value.detach().item())
            loss_inputs = outputs # Re-define loss_inputs for logging block
            if isinstance(loss_inputs, dict): 
                depth_struct = loss_inputs.get("depth")
                if isinstance(depth_struct, dict):
                    bin_prob = depth_struct.get("bin_prob")
                    if bin_prob is not None:
                        high_conf = (bin_prob.amax(dim=1, keepdim=True) > 0.5).float().mean()
                        metrics_payload["train/depth_high_conf"] = float(high_conf.detach().item())
            global_step = global_step_base + step
            log_metrics_fn(metrics_payload, global_step)
        if progress_bar is not None:
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")
        if log_visuals and dataset_cfg is not None and log_visuals_fn is not None:
            should_log_visuals = (not sample_visuals) or ((step + 1) % max(1, log_interval) == 0)
            if should_log_visuals:
                viz_resized = _resize_outputs_for_eval(viz_outputs, dataset_cfg.image_size)
                sample_visuals = prepare_visuals(
                    images, viz_resized, targets, dataset_cfg, task_names, max_visuals=max_visuals
                )
                if sample_visuals:
                    global_step = global_step_base + step
                    log_visuals_fn(sample_visuals, global_step)
        if ema is not None:
            ema.update(model_ref)
        step_count += 1
    if progress_bar is not None:
        progress_bar.close()
    if scheduler is not None and not scheduler_step_per_batch:
        scheduler.step()
    avg_losses = {k: v / max(1, len(train_loader)) for k, v in loss_sums.items()}
    return running_loss / max(1, len(train_loader)), avg_losses, sample_visuals, step_count


def evaluate(
    model,
    loader,
    criterion,
    device: torch.device,
    *,
    task_names: List[str],
    dataset_cfg: DatasetConfig,
    task_cfg: TaskConfig,
    dataset_name: str,
    mixed_precision: bool = False,
    log_visuals: bool = False,
    max_visuals: int = 2,
    show_progress: bool = False,
    enable_tta: bool = False, # Disabled by default to prevent DDP issues
):
    model.eval()
    model_ref = model.module if hasattr(model, "module") else model
    total_loss = 0.0
    meter = PerformanceMeter(dataset_name, dataset_cfg, task_cfg, task_names)
    meter.reset()
    sample_visuals = []
    iterator = loader if not show_progress else tqdm(loader, desc="Eval", leave=False)
    expects_batch = getattr(model_ref, "expects_batch_dict", False)
    structured_outputs = bool(getattr(model_ref, "outputs_are_structured", False))
    formatter = getattr(model_ref, "format_outputs_for_tasks", None)
    uses_intrinsics = bool(getattr(model_ref, "uses_intrinsics", False))
    requires_full_batch = bool(getattr(model_ref, "requires_full_batch", False))

    def _run_inference(images, intrinsics, batch_payload=None):
        if batch_payload is not None:
            forward_input = batch_payload
        else:
            forward_input = {"images": images} if expects_batch else images
        with _autocast_context(device, mixed_precision):
            forward_kwargs = {}
            if intrinsics is not None and uses_intrinsics and not requires_full_batch:
                forward_kwargs["intrinsics"] = intrinsics
            model_outputs = model(forward_input, **forward_kwargs)

        preds = model_outputs["pred"] if expects_batch else model_outputs
        if structured_outputs:
            if formatter is None:
                raise RuntimeError("Model has structured outputs but no formatter.")
            metrics_ready = formatter(preds)
        else:
            metrics_ready = _normalize_outputs(preds, task_names)
        return preds, metrics_ready

    with torch.no_grad():
        for batch in iterator:
            images, targets, batch_intrinsics = _prepare_batch(batch, device, task_names)
            if requires_full_batch:
                batch = _synchronize_full_batch(batch, images, targets, device)
            
            # Original inference
            forward_payload = batch if (expects_batch and requires_full_batch) else None
            loss_inputs, metrics_outputs = _run_inference(images, batch_intrinsics, forward_payload)
            # Normalize outputs for loss computation (supports tuple outputs)
            if not isinstance(loss_inputs, dict):
                loss_inputs = _normalize_outputs(loss_inputs, task_names)

            # TTA: Horizontal flip
            if enable_tta:
                images_flipped = torch.flip(images, dims=[3])
                
                intrinsics_flipped = None
                if batch_intrinsics is not None:
                    intrinsics_flipped = batch_intrinsics.copy()
                    img_width = images.shape[3]
                    intrinsics_flipped["cx"] = (img_width - 1) - intrinsics_flipped["cx"]

                _, metrics_outputs_flipped = _run_inference(images_flipped, intrinsics_flipped)

                for task, pred in metrics_outputs_flipped.items():
                    pred_unflipped = torch.flip(pred, dims=[3])
                    if task == "normals":
                        pred_unflipped[:, 0:1, :, :] *= -1 # Negate X-channel
                    
                    metrics_outputs[task] = (metrics_outputs[task] + pred_unflipped) / 2.0

            with _autocast_context(device, mixed_precision):
                loss_dict = criterion(loss_inputs, targets, task_names)
                raw_terms = [val for key, val in loss_dict.items() if key.startswith("raw_loss/")]
                if raw_terms:
                    loss = sum(val.detach().item() if torch.is_tensor(val) else float(val) for val in raw_terms)
                else:
                    loss = loss_dict.get("total", sum(loss_dict.values()))

            total_loss += float(loss)
            try:
                metrics_outputs_resized = _resize_outputs_for_eval(metrics_outputs, dataset_cfg.image_size)
                meter.update(metrics_outputs_resized, targets)
            except KeyboardInterrupt:
                # Allow eval to exit gracefully without killing the run.
                print("[evaluate] Interrupted during metrics update; returning partial results.")
                break
            except Exception as exc:
                # Skip bad batches instead of aborting the entire run.
                print(f"[evaluate] Skipping batch due to error: {exc}")
                continue

            if log_visuals and not sample_visuals:
                viz_resized = _resize_outputs_for_eval(metrics_outputs, dataset_cfg.image_size)
                sample_visuals = prepare_visuals(
                    images, viz_resized, targets, dataset_cfg, task_names, max_visuals=max_visuals
                )

    metrics = meter.get_scores(verbose=False)
    return total_loss / max(1, len(loader)), metrics, sample_visuals


__all__ = ["train_one_epoch", "evaluate"]
