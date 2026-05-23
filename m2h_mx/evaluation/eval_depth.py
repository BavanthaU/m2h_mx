# This code is referenced from
# https://github.com/facebookresearch/astmt/
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# License: Attribution-NonCommercial 4.0 International

from __future__ import annotations

import numpy as np
import torch


class DepthMeter:
    def __init__(self, ignore_index=255, max_depth: float | None = None, min_depth: float | None = None):
        self.total_rmses = 0.0
        self.total_log_rmses = 0.0
        self.n_valid = 0.0
        self.ignore_index = ignore_index
        self.max_depth = max_depth
        self.min_depth = min_depth
        self.abs_rel = 0.0
        self.sq_rel = 0.0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        pred, gt = pred.squeeze(), gt.squeeze()

        if self.max_depth is not None and self.min_depth is not None:
            mask = torch.logical_and(gt < self.max_depth, gt > self.min_depth)
        else:
            mask = (gt != self.ignore_index).bool()
        self.n_valid += mask.float().sum().item()

        gt = torch.clamp(gt, min=1e-9)
        pred = torch.clamp(pred, min=1e-9)

        log_rmse_tmp = torch.pow(torch.log(gt[mask]) - torch.log(pred[mask]), 2)
        self.total_log_rmses += log_rmse_tmp.sum().item()

        rmse_tmp = torch.pow(gt[mask] - pred[mask], 2)
        self.total_rmses += rmse_tmp.sum().item()

        self.abs_rel += (torch.abs(gt[mask] - pred[mask]) / gt[mask]).sum().item()
        self.sq_rel += (((gt[mask] - pred[mask]) ** 2) / gt[mask]).sum().item()

    def reset(self):
        self.total_rmses = 0.0
        self.total_log_rmses = 0.0
        self.n_valid = 0.0
        self.abs_rel = 0.0
        self.sq_rel = 0.0

    def get_score(self, verbose: bool = False):
        eval_result = {
            "rmse": np.sqrt(self.total_rmses / max(self.n_valid, 1)),
            "log_rmse": np.sqrt(self.total_log_rmses / max(self.n_valid, 1)),
            "abs_rel": self.abs_rel / max(self.n_valid, 1),
            "sq_rel": self.sq_rel / max(self.n_valid, 1),
        }
        if verbose:
            print("Results for depth prediction")
            for key, value in eval_result.items():
                print(f"{key:>12s}: {value:.4f}")
        return eval_result


__all__ = ["DepthMeter"]
