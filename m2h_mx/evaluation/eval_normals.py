# This code is referenced from
# https://github.com/facebookresearch/astmt/
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# License: Attribution-NonCommercial 4.0 International

from __future__ import annotations

import torch


def _normalize_tensor(input_tensor: torch.Tensor, dim: int):
    norm = torch.norm(input_tensor, p="fro", dim=dim, keepdim=True)
    zero_mask = norm == 0
    norm[zero_mask] = 1
    out = input_tensor.div(norm)
    out[zero_mask.expand_as(out)] = 0
    return out


class NormalsMeter:
    def __init__(self, ignore_index=255):
        self.sum_deg_diff = 0.0
        self.total = 0
        self.ignore_index = ignore_index

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        if pred.dim() == 4 and pred.shape[1] == 3:
            pred_vec = pred
        else:
            pred_vec = pred.permute(0, 3, 1, 2)

        valid_mask = (gt != self.ignore_index).all(dim=1)
        pred_vec = _normalize_tensor(pred_vec, dim=1)
        gt_vec = _normalize_tensor(gt, dim=1)
        deg_diff = torch.rad2deg(
            2 * torch.atan2(torch.norm(pred_vec - gt_vec, dim=1), torch.norm(pred_vec + gt_vec, dim=1))
        )
        deg_diff = torch.masked_select(deg_diff, valid_mask)

        self.sum_deg_diff += torch.sum(deg_diff).cpu().item()
        self.total += deg_diff.numel()

    def get_score(self, verbose: bool = False):
        if self.total == 0:
            return {"mean": 0.0}
        return {"mean": self.sum_deg_diff / self.total}


__all__ = ["NormalsMeter"]
