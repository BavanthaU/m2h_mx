# This code is referenced from
# https://github.com/facebookresearch/astmt/
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# License: Attribution-NonCommercial 4.0 International

from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    def __init__(self, tasks: list[str], loss_ft: nn.ModuleDict, loss_weights: dict[str, float], *, intermediate_supervision: bool = False):
        super().__init__()
        assert set(tasks) == set(loss_ft.keys())
        assert set(tasks) == set(loss_weights.keys())
        self.tasks = tasks
        self.loss_ft = loss_ft
        self.loss_weights = loss_weights
        self.intermediate_supervision = intermediate_supervision

    def forward(self, pred, gt, tasks):
        out = {task: self.loss_ft[task](pred[task], gt[task]) for task in tasks}
        out["total"] = torch.sum(torch.stack([self.loss_weights[t] * out[t] for t in tasks]))

        if self.intermediate_supervision and "inter_preds" in pred:
            inter_preds = pred["inter_preds"]
            losses_inter = {t: self.loss_ft[t](inter_preds[t], gt[t]) for t in tasks if t in inter_preds}
            for key, value in losses_inter.items():
                out[f"inter_{key}"] = value
                out["total"] += self.loss_weights[key] * value

        return out

    def update_weights(self, new_weights: dict[str, float]) -> None:
        self.loss_weights.update(new_weights)


class MultiTaskLossLog(nn.Module):
    def __init__(self, tasks: list[str], loss_ft: nn.ModuleDict, loss_weights: dict[str, float], *, intermediate_supervision: bool = False):
        super().__init__()
        assert set(tasks) == set(loss_ft.keys())
        assert set(tasks) == set(loss_weights.keys())
        self.tasks = tasks
        self.loss_ft = loss_ft
        self.loss_weights = loss_weights
        self.intermediate_supervision = intermediate_supervision

    def forward(self, pred, gt, tasks):
        out = {task: self.loss_ft[task](pred[task], gt[task]) for task in tasks}
        out["total"] = torch.sum(torch.stack([self.loss_weights[t] * torch.log(out[t] + 1e-8) for t in tasks]))

        if self.intermediate_supervision and "inter_preds" in pred:
            inter_preds = pred["inter_preds"]
            losses_inter = {t: self.loss_ft[t](inter_preds[t], gt[t]) for t in tasks if t in inter_preds}
            for key, value in losses_inter.items():
                out[f"inter_{key}"] = value
                out["total"] += self.loss_weights[key] * torch.log(value + 1e-8)

        return out

    def update_weights(self, new_weights: dict[str, float]) -> None:
        self.loss_weights.update(new_weights)


__all__ = ["MultiTaskLoss", "MultiTaskLossLog"]
