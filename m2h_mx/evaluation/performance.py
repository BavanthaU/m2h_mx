"""Performance meter that mirrors the MTMamba evaluation helpers."""

from __future__ import annotations

from typing import Dict, List

import torch

from m2h_mx.configs import DatasetConfig, TaskConfig
from .eval_depth import DepthMeter
from .eval_edge import EdgeMeter
from .eval_normals import NormalsMeter
from .eval_semseg import SemsegMeter
from .eval_semseg_bg import SemsegMeterWithBackground


def _build_meter(task: str, dataset_name: str, dataset_cfg: DatasetConfig, task_cfg: TaskConfig):
    if task == "semseg":
        if dataset_cfg.num_classes >= 41:
            return SemsegMeterWithBackground(dataset_name, ignore_idx=dataset_cfg.ignore_index)
        return SemsegMeter(
            dataset_name,
            ignore_idx=dataset_cfg.ignore_index,
            num_classes=dataset_cfg.num_classes,
        )
    if task == "depth":
        return DepthMeter(
            ignore_index=dataset_cfg.ignore_index,
            max_depth=dataset_cfg.max_depth,
            min_depth=dataset_cfg.min_depth,
        )
    if task == "edge":
        return EdgeMeter(pos_weight=task_cfg.edge_pos_weight, ignore_index=dataset_cfg.ignore_index)
    if task == "normals":
        return NormalsMeter(ignore_index=dataset_cfg.ignore_index)
    return None  # Unsupported task


class PerformanceMeter:
    def __init__(self, dataset_name: str, dataset_cfg: DatasetConfig, task_cfg: TaskConfig, tasks: List[str]):
        normalized = dataset_name.upper()
        if normalized.endswith("_TEMPORAL"):
            normalized = normalized.replace("_TEMPORAL", "")
        self.dataset_name = normalized
        self.dataset_cfg = dataset_cfg
        self.task_cfg = task_cfg
        supported = []
        meters = {}
        for task in tasks:
            meter = _build_meter(task, self.dataset_name, dataset_cfg, task_cfg)
            if meter is None:
                # Skip unsupported tasks (e.g., plane)
                continue
            supported.append(task)
            meters[task] = meter
        self.tasks = supported
        self.meters = meters

    def reset(self):
        for meter in self.meters.values():
            if hasattr(meter, "reset"):
                meter.reset()

    @torch.no_grad()
    def update(self, preds: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]):
        for task in self.tasks:
            if task not in preds or task not in targets:
                continue
            pred = preds[task].detach().cpu()
            gt = targets[task].detach().cpu()
            if task == "semseg":
                logits = pred
                pred_mask = torch.argmax(logits, dim=1, keepdim=True)
                gt_tensor = gt if gt.dim() == 4 else gt.unsqueeze(1)
                self.meters[task].update(pred_mask, gt_tensor)
            elif task == "depth":
                depth_gt = targets.get("depth_metric", gt)
                if torch.is_tensor(depth_gt):
                    depth_gt = depth_gt.detach().cpu()
                self.meters[task].update(pred, depth_gt)
            elif task == "edge":
                self.meters[task].update(pred, gt)
            elif task == "normals":
                if gt.dim() == 3:
                    gt = gt.unsqueeze(0)
                if gt.shape[1] != 3:
                    gt = gt.permute(0, 3, 1, 2)
                self.meters[task].update(pred, gt)

    def get_scores(self, verbose: bool = False):
        return {task: meter.get_score(verbose=verbose) for task, meter in self.meters.items()}


__all__ = ["PerformanceMeter"]
