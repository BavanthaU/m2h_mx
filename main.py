"""Training entry point for the M2H-MX architecture."""
from __future__ import annotations

import argparse
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from torch.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LinearLR, SequentialLR, OneCycleLR

from m2h_mx.configs import ExperimentConfig, load_config
from m2h_mx.data import build_dataloader
from m2h_mx.utils import evaluate, save_checkpoint, setup_logger, train_one_epoch
from m2h_mx.utils.checkpoint import load_checkpoint
from m2h_mx.utils.visuals import build_visual_panel


class ModelEMA:
    """Simple EMA wrapper for model parameters."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.state_dict().items()
            if torch.is_floating_point(param)
        }
        self.backup: Dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.state_dict().items():
                if name not in self.shadow or not torch.is_floating_point(param):
                    continue
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        with torch.no_grad():
            for name, param in model.state_dict().items():
                if name in self.shadow and torch.is_floating_point(param):
                    self.backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name])

    def restore(self, model: nn.Module) -> None:
        if not self.backup:
            return
        with torch.no_grad():
            for name, param in model.state_dict().items():
                if name in self.backup and torch.is_floating_point(param):
                    param.copy_(self.backup[name])
        self.backup = {}


class M2H_MX_Loss(nn.Module):
    """Adapter that feeds structured predictions into the model's internal loss."""

    def __init__(self, model, **kwargs) -> None:
        super().__init__()
        self.model = model

    def forward(self, outputs: Dict, targets: Dict[str, torch.Tensor], task_names):
        batch = {}
        if "semseg" in task_names and "semseg" in targets:
            batch["semseg"] = targets["semseg"]
        if "edge" in task_names and "edge" in targets:
            batch["edge"] = targets["edge"]
        if "depth" in task_names and "depth" in targets:
            batch["depth"] = targets["depth"]
        if "normals" in task_names and "normals" in targets:
            batch["normals"] = targets["normals"]

        loss_dict = self.model.compute_losses(outputs, batch)
        return loss_dict


def _loss_weight_map(loss_weights) -> Dict[str, float]:
    mapping = {}
    for key, value in (loss_weights or {}).items():
        key_l = key.lower()
        if key_l.startswith("sem"):
            mapping["semseg"] = float(value)
        elif key_l.startswith("dep"):
            mapping["depth"] = float(value)
        elif key_l.startswith("edge"):
            mapping["edge"] = float(value)
        elif key_l.startswith("norm"):
            mapping["normals"] = float(value)
    return mapping


def _filter_state_dict_to_model(state_dict: Dict[str, torch.Tensor], model: nn.Module, logger=None) -> Dict[str, torch.Tensor]:
    """Keep only parameters that exist in the model with matching shapes."""
    model_sd = model.state_dict()
    filtered: Dict[str, torch.Tensor] = {}
    skipped = []
    for k, v in state_dict.items():
        tgt = model_sd.get(k)
        if tgt is None or tgt.shape != v.shape:
            skipped.append(k)
            continue
        filtered[k] = v
    if logger is not None and skipped:
        logger.warning("Skipped %d params with mismatched key/shape (e.g., %s)", len(skipped), skipped[:3])
    return filtered


def _num_classes(cfg: ExperimentConfig) -> int:
    return int(cfg.model.num_classes or cfg.dataset.num_classes)


def _min_depth(cfg: ExperimentConfig) -> float:
    value = cfg.model.min_depth if cfg.model.min_depth is not None else cfg.dataset.min_depth
    return float(0.0 if value is None else value)


def _max_depth(cfg: ExperimentConfig) -> float:
    value = cfg.model.max_depth if cfg.model.max_depth is not None else cfg.dataset.max_depth
    return float(80.0 if value is None else value)


def _model_family(cfg: ExperimentConfig) -> str:
    arch = str(cfg.model.arch).lower()
    if arch in {"m2h_mx_v3", "m2h_mx_v3_large"}:
        return "dense_aux"
    if arch in {"m2h_mx_v3_1", "m2h_mx_v3_1_large"}:
        return "semdepth"
    if arch not in {"m2h_mx_b", "m2h_mx_l", "m2h_mx_base", "m2h_mx_large"}:
        raise ValueError(f"Unsupported M2H-MX architecture '{cfg.model.arch}'.")
    if getattr(cfg.tasks, "include_edge", False) or getattr(cfg.tasks, "include_normals", False):
        return "dense_aux"
    return "semdepth"


def _is_large_variant(cfg: ExperimentConfig) -> bool:
    arch = str(cfg.model.arch).lower()
    if arch in {"m2h_mx_l", "m2h_mx_large", "m2h_mx_v3_large", "m2h_mx_v3_1_large"}:
        return True
    if arch in {"m2h_mx_b", "m2h_mx_base", "m2h_mx_v3", "m2h_mx_v3_1"}:
        return False
    backbone_name = str(getattr(cfg.m2h_mx, "backbone_name", "") or "").lower()
    return "vitl" in backbone_name or "large" in backbone_name


def _default_backbone_name(cfg: ExperimentConfig) -> str:
    if _is_large_variant(cfg):
        return "facebook/dinov3-vitl16-pretrain-lvd1689m"
    return "facebook/dinov3-vitb16-pretrain-lvd1689m"


def _backbone_name(cfg: ExperimentConfig, mx_cfg) -> str:
    default = _default_backbone_name(cfg)
    configured = str(getattr(mx_cfg, "backbone_name", "") or "")
    base_default = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    if _is_large_variant(cfg) and configured == base_default:
        return default
    return configured or default


def _layer_indices_for(backbone_name: str, configured) -> List[int]:
    if configured is not None:
        return list(configured)
    return [5, 11, 17, 23] if "vitl" in backbone_name.lower() else [2, 5, 8, 11]


def _build_model_cfg(cfg: ExperimentConfig):
    if cfg.m2h_mx is None:
        raise RuntimeError("Config missing 'm2h_mx' section required for M2H-MX.")
    mx_cfg = cfg.m2h_mx
    loss_cfg = cfg.loss
    weight_map = _loss_weight_map(getattr(loss_cfg, "weights", {}))
    aux_weights = dict(getattr(mx_cfg, "aux_weights", {}) or {})
    aux_weights["depth"] = float(getattr(mx_cfg, "depth_aux_weight", aux_weights.get("depth", 0.0)))
    backbone_name = _backbone_name(cfg, mx_cfg)
    layer_indices = _layer_indices_for(backbone_name, getattr(mx_cfg, "intermediate_layer_indices", None))

    if _model_family(cfg) == "dense_aux":
        from m2h_mx.models.m2h_mx_v3 import M2H_MX_V3_Config

        consistency_dn = getattr(loss_cfg, "consistency_depth_normals", mx_cfg.consistency_dn)
        consistency_se = getattr(loss_cfg, "consistency_sem_edge", mx_cfg.consistency_se)
        geom_weight = getattr(loss_cfg, "geom_consistency_weight", 0.5)
        return M2H_MX_V3_Config(
            decoder_dim=mx_cfg.decoder_dim,
            num_seg_classes=_num_classes(cfg),
            ltc_window_size=mx_cfg.ltc_window_size,
            min_depth=_min_depth(cfg),
            max_depth=_max_depth(cfg),
            depth_bins=getattr(mx_cfg, "depth_bins", 64),
            focal_for_edges=cfg.loss.focal_for_edges,
            hm_d_state=mx_cfg.hm_d_state,
            hm_drop_path=mx_cfg.hm_drop_path,
            gtf_extra_levels=mx_cfg.gtf_extra_levels,
            train_last_n_blocks=mx_cfg.train_last_n_blocks,
            intermediate_layer_indices=layer_indices,
            num_register_tokens=getattr(mx_cfg, "num_register_tokens", 4),
            use_rgm=bool(getattr(mx_cfg, "use_rgm", True)),
            feed_register_tokens=bool(getattr(mx_cfg, "feed_register_tokens", True)),
            use_lora=getattr(mx_cfg, "use_lora", True),
            lora_rank=int(getattr(mx_cfg, "lora_rank", 16)),
            lora_alpha=float(getattr(mx_cfg, "lora_alpha", 16.0)),
            lora_dropout=float(getattr(mx_cfg, "lora_dropout", 0.05)),
            aux_weights=aux_weights,
            consistency_dn=consistency_dn,
            consistency_se=consistency_se,
            geom_consistency_weight=geom_weight,
            use_uncertainty=loss_cfg.use_uncertainty_balancer,
            task_weights=weight_map,
            depth_scale_weight=getattr(loss_cfg, "depth_scale_weight", 0.0),
            edge_refine_threshold=getattr(mx_cfg, "edge_refine_threshold", None),
            edge_refine_strength=getattr(mx_cfg, "edge_refine_strength", 0.0),
            depth_coarse_weight=getattr(loss_cfg, "depth_coarse_weight", 0.0),
            depth_offset_weight=getattr(loss_cfg, "depth_offset_weight", 0.0),
            depth_bin_weight=getattr(loss_cfg, "depth_bin_weight", 0.0),
            edge_dice_weight=getattr(loss_cfg, "edge_dice_weight", 0.0),
            backbone_name=backbone_name,
            backbone_type=str(getattr(mx_cfg, "backbone_type", "dinov3")).lower(),
            backbone_id=getattr(mx_cfg, "backbone_id", None),
            backbone_weights_path=getattr(mx_cfg, "backbone_weights_path", None),
            freeze_backbone=bool(getattr(mx_cfg, "freeze_backbone", True)),
            use_ctm=bool(getattr(mx_cfg, "use_ctm", True)),
            use_msca=bool(getattr(mx_cfg, "use_msca", True)),
            wandb_project=getattr(mx_cfg, "wandb_project", "m2h_mx"),
            wandb_group=getattr(mx_cfg, "wandb_group", None),
            wandb_run_name=getattr(mx_cfg, "wandb_run_name", None),
            wandb_tags=list(getattr(mx_cfg, "wandb_tags", []) or []),
        )

    from m2h_mx.models.m2h_mx_v3_1 import M2H_MX_V31_Config

    return M2H_MX_V31_Config(
        decoder_dim=mx_cfg.decoder_dim,
        num_seg_classes=_num_classes(cfg),
        ltc_window_size=mx_cfg.ltc_window_size,
        min_depth=_min_depth(cfg),
        max_depth=_max_depth(cfg),
        depth_bins=getattr(mx_cfg, "depth_bins", 64),
        hm_d_state=mx_cfg.hm_d_state,
        hm_drop_path=mx_cfg.hm_drop_path,
        gtf_extra_levels=mx_cfg.gtf_extra_levels,
        train_last_n_blocks=mx_cfg.train_last_n_blocks,
        intermediate_layer_indices=layer_indices,
        num_register_tokens=getattr(mx_cfg, "num_register_tokens", 4),
        use_lora=getattr(mx_cfg, "use_lora", True),
        lora_rank=int(getattr(mx_cfg, "lora_rank", 16)),
        lora_alpha=float(getattr(mx_cfg, "lora_alpha", 16.0)),
        lora_dropout=float(getattr(mx_cfg, "lora_dropout", 0.05)),
        aux_weights=aux_weights,
        use_uncertainty=loss_cfg.use_uncertainty_balancer,
        task_weights=weight_map,
        depth_scale_weight=getattr(loss_cfg, "depth_scale_weight", 0.0),
        depth_coarse_weight=getattr(loss_cfg, "depth_coarse_weight", 0.0),
        depth_offset_weight=getattr(loss_cfg, "depth_offset_weight", 0.0),
        depth_bin_weight=getattr(loss_cfg, "depth_bin_weight", 0.0),
        backbone_name=backbone_name,
        backbone_type=str(getattr(mx_cfg, "backbone_type", "dinov3")).lower(),
        backbone_id=getattr(mx_cfg, "backbone_id", None),
        backbone_weights_path=getattr(mx_cfg, "backbone_weights_path", None),
        freeze_backbone=bool(getattr(mx_cfg, "freeze_backbone", True)),
    )


def _build_optimizer(model: nn.Module, optim_cfg, mx_cfg) -> torch.optim.Optimizer:
    base_lr = optim_cfg.lr
    backbone_lr = base_lr * mx_cfg.backbone_lr_scale

    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("hfa_adapter."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": base_lr},
    ]

    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=optim_cfg.weight_decay, betas=optim_cfg.betas)
    return optimizer


def _build_scheduler(optimizer, optim_cfg, total_epochs: int, steps_per_epoch: int | None = None):
    scheduler_cfg = getattr(optim_cfg, "scheduler", {}) or {}
    scheduler_name = (scheduler_cfg.get("type", "none") or "none").lower()

    if scheduler_name == "none":
        return None

    warmup_epochs = max(int(getattr(optim_cfg, "warmup_epochs", 0)), 0)
    
    main_scheduler = None
    if scheduler_name == "cosine":
        main_epochs = max(total_epochs - warmup_epochs, 1)
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=main_epochs,
            eta_min=float(scheduler_cfg.get("min_lr", 0.0)),
        )
    elif scheduler_name == "cosine_restarts":
        main_epochs = max(total_epochs - warmup_epochs, 1)
        cycles = int(scheduler_cfg.get("cycles", 1))
        t_0 = max(1, main_epochs // cycles)
        main_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=t_0,
            T_mult=1,
            eta_min=float(scheduler_cfg.get("min_lr", 0.0)),
        )
    elif scheduler_name == "onecycle":
        if steps_per_epoch is None or steps_per_epoch <= 0:
            raise ValueError("OneCycleLR requires a valid steps_per_epoch.")
        max_lr_factor = float(scheduler_cfg.get("max_lr_factor", 1.0))
        max_lr = [group["lr"] * max_lr_factor for group in optimizer.param_groups]
        main_scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=total_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=float(scheduler_cfg.get("pct_start", 0.1)),
            anneal_strategy=scheduler_cfg.get("anneal_strategy", "cos"),
            div_factor=float(scheduler_cfg.get("div_factor", 25.0)),
            final_div_factor=float(scheduler_cfg.get("final_div_factor", 1e4)),
        )
        setattr(main_scheduler, "_step_per_batch", True)
    else:
        raise ValueError(f"Unsupported scheduler type '{scheduler_name}'.")

    if warmup_epochs > 0:
        start_factor = float(getattr(optim_cfg, "warmup_start_factor", 0.1))
        linear_warmup = LinearLR(
            optimizer,
            start_factor=start_factor,
            total_iters=warmup_epochs,
        )
        return SequentialLR(
            optimizer,
            schedulers=[linear_warmup, main_scheduler],
            milestones=[warmup_epochs],
        )
    
    return main_scheduler


def _optimizer_state_is_compatible(optimizer: torch.optim.Optimizer, state_dict: Dict[str, object]) -> Tuple[bool, Optional[str]]:
    """Check that the checkpoint optimizer structure matches the current optimizer."""
    param_groups = state_dict.get("param_groups")
    if not isinstance(param_groups, list):
        return True, None

    current_groups = optimizer.param_groups
    if len(param_groups) != len(current_groups):
        return False, f"checkpoint has {len(param_groups)} param groups but optimizer has {len(current_groups)}"

    for idx, (saved_group, current_group) in enumerate(zip(param_groups, current_groups), start=1):
        saved_params = saved_group.get("params", [])
        current_params = current_group.get("params", [])
        if len(saved_params) != len(current_params):
            return (
                False,
                f"group {idx} parameter count mismatch (checkpoint={len(saved_params)}, current={len(current_params)})",
            )

    return True, None


def _metric_value(metrics: Dict, spec: str) -> Optional[float]:
    try:
        task_key, metric_key = spec.split("_", 1)
    except ValueError:
        return None
    task_map = {
        "sem": "semseg",
        "dep": "depth",
        "nor": "normals",
        "edge": "edge",
    }
    task = task_map.get(task_key[:3])
    if task is None or task not in metrics:
        return None
    metric_dict = metrics[task]
    # Normalize keys for lenient matching (e.g., AbsRel vs abs_rel).
    normalized = {k.lower().replace("_", ""): v for k, v in metric_dict.items()}
    target_key = metric_key.lower().replace("_", "")
    return metric_dict.get(metric_key) or normalized.get(target_key)


def _metric_prefers_higher(metric_name: str) -> bool:
    lower_is_better = {"absrel", "rmse", "mae", "rel", "relsq"}
    return metric_name.lower() not in lower_is_better


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the M2H-MX model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/nyudv2/m2h_mx_l.yaml",
        help="Path to the YAML experiment config.",
    )
    parser.add_argument("--resume", type=str, default="", help="Resume from checkpoint.")
    parser.add_argument("--output-dir", type=str, default="", help="Override output directory.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run evaluation only.")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        help="Dataset split to evaluate when --eval-only is set.",
    )
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default="m2h_mx", help="WandB project name.")
    parser.add_argument("--wandb-run-name", type=str, default="", help="Optional WandB run name.")
    parser.add_argument("--wandb-entity", type=str, default="", help="Optional WandB entity/team.")
    parser.add_argument("--distributed", action="store_true", help="Use DistributedDataParallel via torchrun.")
    parser.add_argument(
        "--eval-use-ema",
        dest="eval_use_ema",
        action="store_true",
        help="Force evaluations to temporarily swap in EMA weights.",
    )
    parser.add_argument(
        "--no-eval-use-ema",
        dest="eval_use_ema",
        action="store_false",
        help="Force evaluations to run with the raw (non-EMA) weights.",
    )
    parser.set_defaults(eval_use_ema=None)
    return parser.parse_args()


def _log_wandb_metrics(wandb_run, metrics: Dict[str, float], step: int) -> None:
    if wandb_run is None:
        return
    wandb_run.log(metrics, step=step)


def _log_optimizer_lrs(wandb_run, optimizer: torch.optim.Optimizer, step: int) -> None:
    if wandb_run is None:
        return
    lr_payload = {}
    # Assumes backbone is group 0, head is group 1
    lr_payload["lr/backbone"] = optimizer.param_groups[0]['lr']
    lr_payload["lr/head"] = optimizer.param_groups[1]['lr']
    wandb_run.log(lr_payload, step=step)


def _log_wandb_visuals(wandb_run, samples, step: int) -> None:
    if wandb_run is None or not samples:
        return
    import wandb as _wandb
    
    payload = {}
    for idx, sample in enumerate(samples): # Log all provided samples
        panel = build_visual_panel(sample)
        if panel is None:
            continue
        payload[f"train_samples/sample_{idx}"] = _wandb.Image(Image.fromarray(panel))
    if payload:
        wandb_run.log(payload, step=step)


def _log_wandb_eval_visuals(wandb_run, samples, step: int) -> None:
    if wandb_run is None or not samples:
        return
    import wandb as _wandb

    payload = {}
    for idx, sample in enumerate(samples):
        panel = build_visual_panel(sample)
        if panel is None:
            continue
        payload[f"val_samples/sample_{idx}"] = _wandb.Image(Image.fromarray(panel))
    if payload:
        wandb_run.log(payload, step=step)


def _init_wandb(args, cfg, output_dir, is_main_process):
    mx_cfg = getattr(cfg, "m2h_mx", None)
    cfg_wandb_enabled = bool(getattr(mx_cfg, "use_wandb", False))
    if (not args.use_wandb and not cfg_wandb_enabled) or not is_main_process:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("Weights & Biases requested but not installed. Please `pip install wandb`.") from exc

    use_ctm = bool(getattr(mx_cfg, "use_ctm", True))
    use_msca = bool(getattr(mx_cfg, "use_msca", True))
    if use_ctm and use_msca:
        variant = "full"
    elif use_ctm:
        variant = "plus_ctm"
    elif use_msca:
        variant = "plus_msca"
    else:
        variant = "baseline_no_ctm_no_msca"
    dataset_tag = str(getattr(cfg.dataset, "name", "dataset")).lower()
    if dataset_tag == "nyud":
        dataset_tag = "nyudv2"
    model_tag = "m2h-mx-l" if _is_large_variant(cfg) else "m2h-mx-b"
    tags = [dataset_tag, "m2h-mx", str(getattr(mx_cfg, "backbone_type", "dinov3")).lower(), model_tag, variant]
    tags.extend(list(getattr(mx_cfg, "wandb_tags", []) or []))
    deduped_tags = list(dict.fromkeys(tag for tag in tags if tag))

    run_name = args.wandb_run_name or getattr(mx_cfg, "wandb_run_name", None) or Path(args.config).stem
    project = getattr(mx_cfg, "wandb_project", None) or args.wandb_project or "m2h_mx"
    group = getattr(mx_cfg, "wandb_group", None)
    run = wandb.init(
        project=project,
        name=run_name,
        group=group,
        tags=deduped_tags,
        entity=args.wandb_entity or None,
        config=cfg.to_dict(),
        dir=str(output_dir),
    )
    run.config.update(cfg.to_dict(), allow_val_change=True)
    return run


def main():
    args = parse_args()
    cfg = load_config(args.config)

    is_distributed = args.distributed
    world_size = 1
    rank = 0
    local_rank = 0
    if is_distributed:
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    is_main_process = rank == 0

    output_dir = Path(args.output_dir or cfg.training.output_dir)
    if is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logger to only log on the main process
    import logging
    log_level = logging.INFO if is_main_process else logging.CRITICAL
    log_file = output_dir / "train.log" if is_main_process else None
    logger = setup_logger("m2h_mx", log_file, level=log_level)

    if is_main_process:
        logger.info("Loaded config from %s", args.config)

    # Initialize wandb BEFORE any other operations that might create multiple runs
    wandb_run = _init_wandb(args, cfg, output_dir, is_main_process)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if is_main_process:
        logger.info("Using device: %s", device)

    model_cfg = _build_model_cfg(cfg)
    if _model_family(cfg) == "dense_aux":
        from m2h_mx.models.m2h_mx_v3 import build_model as build_model_v3

        model = build_model_v3(model_cfg).to(device)
    else:
        from m2h_mx.models.m2h_mx_v3_1 import build_model as build_model_v31

        model = build_model_v31(model_cfg).to(device)
    # Optionally freeze everything except the temporal aligner to keep training minimal.
    if getattr(cfg.training, "train_temporal_only", False) and hasattr(model, "temporal_aligner"):
        frozen = 0
        trainable = 0
        for name, param in model.named_parameters():
            param.requires_grad = False
            frozen += 1
        for name, param in model.named_parameters():
            if "temporal_aligner" in name:
                param.requires_grad = True
                trainable += 1
        if is_main_process and logger is not None:
            logger.info("Temporal-only training enabled: %d params frozen, %d params trainable (temporal_aligner).", frozen, trainable)
    if is_distributed:
        ddp_kwargs = {}
        if device.type == "cuda":
            ddp_kwargs.update(device_ids=[local_rank], output_device=local_rank)
        ddp_kwargs.setdefault("find_unused_parameters", True)
        model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
        if getattr(cfg.loss, "use_uncertainty_balancer", False) and hasattr(model, "_set_static_graph"):
            # Disable static graph when temporal paths can change parameter usage.
            if not getattr(cfg.dataset, "temporal_pairs", False) and getattr(cfg.training, "use_static_graph", True):
                model._set_static_graph()
    model_to_save = model.module if hasattr(model, "module") else model

    task_names = []
    if getattr(cfg.tasks, "include_semseg", False): task_names.append("semseg")
    if getattr(cfg.tasks, "include_depth", False): task_names.append("depth")
    if getattr(cfg.tasks, "include_normals", False): task_names.append("normals")
    if getattr(cfg.tasks, "include_edge", False): task_names.append("edge")


    loss_module = M2H_MX_Loss(model_to_save).to(device)

    optimizer = _build_optimizer(model, cfg.optimization, cfg.m2h_mx)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda" and cfg.training.mixed_precision))
    ema = ModelEMA(model_to_save, cfg.training.ema_decay) if cfg.training.ema_decay else None
    use_ema_for_eval = bool(cfg.training.eval_use_ema)
    if args.eval_use_ema is not None:
        use_ema_for_eval = args.eval_use_ema

    train_loader = None
    train_sampler = None
    if not args.eval_only:
        _, train_loader, train_sampler = build_dataloader(
            cfg.dataset,
            cfg.training,
            cfg.tasks,
            shuffle=True,
            split="train",
            distributed=is_distributed,
            rank=rank,
            world_size=world_size,
        )
    eval_split = args.split if args.eval_only else "val"
    # Build eval loader on all ranks to keep DDP steps aligned during validation.
    _, val_loader, _ = build_dataloader(
        cfg.dataset,
        cfg.training,
        cfg.tasks,
        shuffle=False,
        split=eval_split,
        distributed=False,
    )
    temporal_cfg = None
    if getattr(cfg.dataset, "temporal_pairs", False) and getattr(cfg.loss, "temporal_kl_weight", 0.0) > 0:
        warmup_frac = 0.0
        if getattr(cfg.loss, "temporal_kl_warmup_epochs", 0) > 0 and cfg.training.epochs > 0:
            warmup_frac = cfg.loss.temporal_kl_warmup_epochs / float(cfg.training.epochs)
        temporal_cfg = {
            "weight": float(getattr(cfg.loss, "temporal_kl_weight", 0.0)),
            "tau_base": float(getattr(cfg.loss, "temporal_tau_base", 0.03)),
            "tau_slope": float(getattr(cfg.loss, "temporal_tau_slope", 0.01)),
            "min_ratio": float(getattr(cfg.loss, "temporal_min_stable_ratio", 0.0)),
            "weak_ratio": float(getattr(cfg.loss, "temporal_weak_ratio", 0.0)),
            "pose_noise_rot": float(getattr(cfg.loss, "temporal_pose_noise_rot_deg", 0.0)),
            "pose_noise_trans": float(getattr(cfg.loss, "temporal_pose_noise_trans_m", 0.0)),
            "warmup_frac": warmup_frac,
            "use_learned_align": True,
            "temporal_only": bool(getattr(cfg.training, "train_temporal_only", False)),
            "bidirectional": bool(getattr(cfg.loss, "temporal_bidirectional", False)),
            "feat_l1_weight": float(getattr(cfg.loss, "temporal_feat_l1_weight", 0.0)),
            "mask_entropy_weight": float(getattr(cfg.loss, "temporal_mask_entropy_weight", 0.0)),
        }

    steps_per_epoch = max(1, len(train_loader)) if train_loader is not None else 1
    scheduler = _build_scheduler(optimizer, cfg.optimization, cfg.training.epochs, steps_per_epoch=steps_per_epoch)
    total_steps = cfg.training.epochs * steps_per_epoch
    scheduler_loaded_from_ckpt = False

    start_epoch = 0
    global_step = 0
    is_finetune = bool(getattr(cfg.training, "finetune", False))
    ema_state_loaded = False

    if args.resume:
        checkpoint = load_checkpoint(args.resume, map_location=device)
        state_dict = checkpoint.get("model") if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        filtered_state = _filter_state_dict_to_model(new_state_dict, model_to_save, logger if is_main_process else None)
        model_to_save.load_state_dict(filtered_state, strict=False)
        is_ddp_checkpoint = any(k.startswith("module.") for k in state_dict.keys())
        if isinstance(checkpoint, dict):
            optimizer_state = checkpoint.get("optimizer")
            resume_ddp_on_single_gpu = is_ddp_checkpoint and not is_distributed
            if optimizer_state is not None:
                if resume_ddp_on_single_gpu:
                    if is_main_process:
                        logger.warning("Resuming DDP checkpoint on single GPU. Optimizer state will be reset.")
                elif not is_finetune:
                    compatible, reason = _optimizer_state_is_compatible(optimizer, optimizer_state)
                    if not compatible:
                        if is_main_process:
                            logger.warning(
                                "Skipping optimizer state load from %s due to mismatch: %s",
                                args.resume,
                                reason,
                            )
                    else:
                        try:
                            optimizer.load_state_dict(optimizer_state)
                        except (ValueError, RuntimeError) as exc:
                            if is_main_process:
                                logger.warning(
                                    "Failed to load optimizer state from %s (%s). Optimizer will be reset.",
                                    args.resume,
                                    exc,
                                )
                        else:
                            # Rebuild scheduler to refresh param group entries (e.g., OneCycle max_lr).
                            scheduler = _build_scheduler(
                                optimizer, cfg.optimization, cfg.training.epochs, steps_per_epoch=steps_per_epoch
                            )
            if scheduler and "scheduler" in checkpoint and checkpoint["scheduler"] is not None and not is_finetune:
                try:
                    scheduler.load_state_dict(checkpoint["scheduler"])
                    scheduler_loaded_from_ckpt = True
                except Exception as exc:
                    if is_main_process and logger is not None:
                        logger.warning(
                            "Skipping scheduler state load from %s due to error: %s",
                            args.resume,
                            exc,
                        )
            if "scaler" in checkpoint and scaler and checkpoint["scaler"] is not None:
                scaler.load_state_dict(checkpoint["scaler"])
            if "ema" in checkpoint and checkpoint["ema"] is not None and ema is not None:
                ema_state_dict = checkpoint["ema"]
                new_ema_state_dict = {}
                for k, v in ema_state_dict.items():
                    if k.startswith("module."):
                        new_ema_state_dict[k[7:]] = v
                    else:
                        new_ema_state_dict[k] = v
                new_ema_state_dict = _filter_state_dict_to_model(
                    new_ema_state_dict, model_to_save, logger if is_main_process else None
                )
                ema.shadow.update(new_ema_state_dict)
                ema_state_loaded = True
            start_epoch = checkpoint.get("epoch", 0)
            global_step = start_epoch * (len(train_loader) if train_loader is not None else 0)
            if is_finetune:
                start_epoch = 0
                global_step = 0
                scheduler_loaded_from_ckpt = False
                if is_main_process and logger is not None:
                    logger.info("Finetune mode enabled; resetting epoch and global step despite resume.")
        if is_main_process:
            logger.info("Resumed from %s", args.resume)
    if args.eval_only and use_ema_for_eval and ema is not None and not ema_state_loaded:
        use_ema_for_eval = False
        if is_main_process and logger is not None:
            logger.warning("EMA evaluation requested but no EMA state was loaded; using raw model weights.")
    # Fallback to DataParallel for temporal-only single-process multi-GPU use.
    if (not is_distributed) and torch.cuda.device_count() > 1 and getattr(cfg.training, "train_temporal_only", False):
        model = torch.nn.DataParallel(model)
        model_to_save = model.module

    if scheduler is not None and start_epoch > 0 and not scheduler_loaded_from_ckpt:
        step_per_batch = bool(getattr(scheduler, "_step_per_batch", False))
        advance_steps = start_epoch * steps_per_epoch if step_per_batch else start_epoch
        for _ in range(advance_steps):
            scheduler.step()
        if is_main_process and logger is not None:
            logger.info(
                "Advanced scheduler by %d %s to keep LR schedule aligned after resume.",
                advance_steps,
                "steps" if step_per_batch else "epochs",
            )

    validation_cfg = cfg.validation
    val_interval = validation_cfg.interval_steps if validation_cfg else 0
    best_specs = validation_cfg.save_best_on if validation_cfg else []
    keep_only_best_ckpt = bool(getattr(validation_cfg, "keep_only_best_checkpoint", False)) if validation_cfg else False
    save_best_weights_copy = bool(getattr(validation_cfg, "save_best_weights_copy", True)) if validation_cfg else True
    save_latest_ckpt = bool(getattr(cfg.training, "save_latest", True))
    best_metrics: Dict[str, Tuple[float, Path]] = {}
    last_eval_step = 0

    if args.eval_only:
        if val_loader is None:
            raise RuntimeError("Validation loader unavailable for evaluation.")
        if use_ema_for_eval and ema is not None:
            ema.apply_shadow(model_to_save)
        val_loss, metrics, val_visuals = evaluate(
            model,
            val_loader,
            loss_module,
            device,
            task_names=task_names,
            dataset_cfg=cfg.dataset,
            task_cfg=cfg.tasks,
            dataset_name=cfg.dataset.name,
            mixed_precision=scaler.is_enabled() if scaler else False,
            log_visuals=bool(wandb_run),
            max_visuals=4,
            show_progress=is_main_process,
        )
        if use_ema_for_eval and ema is not None:
            ema.restore(model_to_save)
        if is_main_process:
            logger.info("Eval loss %.4f metrics %s", val_loss, metrics)
        if wandb_run:
            payload = {"eval/loss": val_loss}
            for task, vals in metrics.items():
                for key, value in vals.items():
                    payload[f"eval/{task}_{key}"] = value
            _log_wandb_metrics(wandb_run, payload, step=global_step)
            if val_visuals:
                _log_wandb_eval_visuals(wandb_run, val_visuals, step=global_step)
        if is_distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    for epoch in range(start_epoch, cfg.training.epochs):
        if is_distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        metrics = {}
        epoch_start_time = time.perf_counter()
        train_loss, train_breakdown, train_visuals, steps = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=loss_module,
            optimizer=optimizer,
            device=device,
            task_names=task_names,
            dataset_cfg=cfg.dataset,
            scaler=scaler if scaler and scaler.is_enabled() else None,
            mixed_precision=scaler.is_enabled() if scaler else False,
            logger=logger if is_main_process else None,
            log_interval=cfg.training.log_interval,            
            log_metrics_fn=(
                lambda metrics, step: (_log_wandb_metrics(wandb_run, metrics, step), _log_optimizer_lrs(wandb_run, optimizer, step))
            ) if wandb_run is not None and is_main_process else None,
            log_visuals_fn=(lambda samples, step: _log_wandb_visuals(wandb_run, samples, step))
            if wandb_run is not None and is_main_process
            else None,
            log_visuals=is_main_process and bool(wandb_run), # Enable visual generation
            max_visuals=4, # Request 4 training visuals
            show_progress=is_main_process, # Re-enable for simple progress
            global_step_base=global_step,
            ema=ema,
            scheduler=scheduler,
            scheduler_step_per_batch=bool(getattr(scheduler, "_step_per_batch", False)),
            total_steps=total_steps,
            temporal_cfg=temporal_cfg,
        )
        global_step += steps
        epoch_elapsed = max(time.perf_counter() - epoch_start_time, 1e-6)
        iter_time_ms = (epoch_elapsed / max(steps, 1)) * 1000.0
        samples_per_sec = (max(steps, 1) * cfg.training.batch_size * world_size) / epoch_elapsed
        if is_main_process and logger is not None:
            logger.info(
                "Epoch %d runtime: %.2fs | %.2f ms/iter | %.2f samples/s",
                epoch + 1,
                epoch_elapsed,
                iter_time_ms,
                samples_per_sec,
            )
        if wandb_run is not None and is_main_process:
            _log_wandb_metrics(
                wandb_run,
                {
                    "train/epoch_time_s": float(epoch_elapsed),
                    "train/iter_time_ms": float(iter_time_ms),
                    "train/samples_per_sec": float(samples_per_sec),
                },
                step=global_step,
            )

        if is_distributed:
            tensor = torch.tensor([train_loss], device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
            train_loss = tensor.item()

        should_validate = (
            val_loader is not None
            and (val_interval == 0 or (global_step - last_eval_step) >= val_interval)
        )

        if should_validate:
            if use_ema_for_eval and ema is not None:
                ema.apply_shadow(model_to_save)
            val_loss, val_metrics, val_visuals = evaluate(
                model,
                val_loader,
                loss_module,
                device,
                task_names=task_names,
                dataset_cfg=cfg.dataset,
                task_cfg=cfg.tasks,
                dataset_name=cfg.dataset.name,
                mixed_precision=scaler.is_enabled() if scaler else False,
                log_visuals=is_main_process and bool(wandb_run),
                max_visuals=4, # Request 4 validation visuals
                show_progress=is_main_process, # Re-enable for simple progress
            )
            if use_ema_for_eval and ema is not None:
                ema.restore(model_to_save)
            metrics = val_metrics
            last_eval_step = global_step
            if is_main_process:
                logger.info(
                    "Epoch %d/%d - train %.4f val %.4f metrics %s",
                    epoch + 1,
                    cfg.training.epochs,
                    train_loss,
                    val_loss if val_loss is not None else float("nan"),
                    metrics,
                )

            if wandb_run is not None and is_main_process:
                payload = {"train/epoch_loss": train_loss}
                if val_loss is not None:
                    payload["val/loss"] = val_loss
                payload["train/epoch_time_s"] = float(epoch_elapsed)
                payload["train/iter_time_ms"] = float(iter_time_ms)
                payload["train/samples_per_sec"] = float(samples_per_sec)
                for task, vals in metrics.items():
                    for key, value in vals.items():
                        payload[f"val/{task}_{key}"] = value
                _log_wandb_metrics(wandb_run, payload, step=global_step)
                if val_visuals:
                    _log_wandb_eval_visuals(wandb_run, val_visuals, step=global_step)

        if is_distributed:
            # Ensure all ranks stay in lockstep across validation boundaries.
            dist.barrier()

        if is_main_process and metrics:
            sem_miou = _metric_value(metrics, "sem_mIoU")
            depth_rmse = _metric_value(metrics, "dep_RMSE") or _metric_value(metrics, "depth_rmse")
            for spec in best_specs:
                value = _metric_value(metrics, spec)
                if value is None:
                    continue
                higher_better = _metric_prefers_higher(spec.split("_", 1)[-1])
                current_best = best_metrics.get(spec, (None, None))[0]
                improved = (
                    current_best is None
                    or (higher_better and value > current_best)
                    or (not higher_better and value < current_best)
                )
                if improved:
                    if keep_only_best_ckpt:
                        path = output_dir / f"best_{spec}.pt"
                    else:
                        suffix_parts = []
                        if sem_miou is not None:
                            suffix_parts.append(f"miou_{sem_miou:.3f}")
                        if depth_rmse is not None:
                            suffix_parts.append(f"rmse_{depth_rmse:.3f}")
                        suffix = "__" + "_".join(suffix_parts) if suffix_parts else ""
                        path = output_dir / f"best_{spec}{suffix}.pt"

                    previous_best_path = best_metrics.get(spec, (None, None))[1]
                    save_checkpoint(
                        {
                            "model": model_to_save.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict() if scaler and scaler.is_enabled() else None,
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "ema": ema.shadow if ema else None,
                            "scheduler": scheduler.state_dict() if scheduler else None,
                        },
                        path,
                    )
                    if save_best_weights_copy:
                        weights_path = path.with_name(path.stem + "_weights.pt")
                        torch.save(model_to_save.state_dict(), weights_path)
                    best_metrics[spec] = (value, path)
                    if keep_only_best_ckpt and previous_best_path and previous_best_path != path:
                        previous_best_weights = previous_best_path.with_name(previous_best_path.stem + "_weights.pt")
                        try:
                            previous_best_path.unlink(missing_ok=True)
                        except Exception:
                            pass
                        try:
                            previous_best_weights.unlink(missing_ok=True)
                        except Exception:
                            pass
                    if wandb_run is not None:
                        wandb_run.summary["best_ckpt"] = str(path)

        if is_main_process and save_latest_ckpt:
            save_checkpoint(
                {
                    "model": model_to_save.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler and scaler.is_enabled() else None,
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "ema": ema.shadow if ema else None,
                    "scheduler": scheduler.state_dict() if scheduler else None,
                },
                output_dir / "latest.pt",
            )
            torch.save(model_to_save.state_dict(), output_dir / "latest_weights.pt")

    if wandb_run:
        wandb_run.finish()
    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
