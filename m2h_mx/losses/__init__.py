"""Loss builders mirroring the MTMamba setup."""

from __future__ import annotations

from typing import Dict, List

import torch.nn as nn

from m2h_mx.configs import DatasetConfig, LossConfig, TaskConfig
from .loss_functions import BalancedBinaryCrossEntropyLoss, CrossEntropyLoss, L1Loss
from .loss_schemes import MultiTaskLoss, MultiTaskLossLog
from .consistency import ConsistencyLossWrapper


def _build_single_loss(task: str, dataset_cfg: DatasetConfig, task_cfg: TaskConfig):
    if task == "semseg":
        return CrossEntropyLoss(ignore_index=dataset_cfg.ignore_index)
    if task == "depth":
        return L1Loss()
    if task == "edge":
        return BalancedBinaryCrossEntropyLoss(
            pos_weight=task_cfg.edge_pos_weight, ignore_index=dataset_cfg.ignore_index
        )
    if task == "normals":
        return L1Loss(normalize=True, ignore_index=dataset_cfg.ignore_index)
    raise ValueError(f"Unsupported task '{task}' for loss construction.")


def build_multitask_criterion(
    task_names: List[str],
    dataset_cfg: DatasetConfig,
    task_cfg: TaskConfig,
    loss_cfg: LossConfig,
):
    loss_ft = nn.ModuleDict({task: _build_single_loss(task, dataset_cfg, task_cfg) for task in task_names})
    weights: Dict[str, float] = {task: loss_cfg.weights.get(task, 1.0) for task in task_names}
    if loss_cfg.scheme.lower() == "log":
        base = MultiTaskLossLog(
            task_names, loss_ft, weights, intermediate_supervision=task_cfg.intermediate_supervision
        )
    else:
        base = MultiTaskLoss(
            task_names, loss_ft, weights, intermediate_supervision=task_cfg.intermediate_supervision
        )
    if (loss_cfg.consistency_depth_edge > 0.0) or (loss_cfg.consistency_sem_normals > 0.0):
        return ConsistencyLossWrapper(
            base,
            depth_edge_weight=loss_cfg.consistency_depth_edge,
            sem_normals_weight=loss_cfg.consistency_sem_normals,
        )
    return base


def combine_task_losses(task_losses: dict, scheme: str, weights: dict, eps: float = 1e-6):
    if scheme == "log":
        # safer: use log1p or clamp to avoid large negative contributions when loss < 1
        return sum(
            weights.get(k, 1.0) * torch.log1p(v.clamp(min=0.0))
            for k, v in task_losses.items()
        )
    if scheme == "sum":
        return sum(weights.get(k, 1.0) * v for k, v in task_losses.items())
    raise ValueError(f"Unsupported loss scheme '{scheme}'.")


__all__ = ["build_multitask_criterion", "ConsistencyLossWrapper"]
