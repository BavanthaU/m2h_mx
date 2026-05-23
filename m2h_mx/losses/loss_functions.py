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
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.module import Module


class CrossEntropyLoss(nn.Module):
    """Cross entropy loss with ignore regions."""

    def __init__(self, ignore_index=255, class_weight=None, balanced=False):
        super().__init__()
        self.ignore_index = ignore_index
        if balanced:
            assert class_weight is None
        self.balanced = balanced
        if class_weight is not None:
            self.register_buffer("class_weight", class_weight)
        else:
            self.class_weight = None

    def forward(self, out, label, reduction: str = "mean"):
        label = torch.squeeze(label, dim=1).long()
        if self.balanced:
            mask = label != self.ignore_index
            masked_label = torch.masked_select(label, mask)
            assert torch.max(masked_label) < 2  # binary
            num_labels_neg = torch.sum(1.0 - masked_label)
            num_total = torch.numel(masked_label)
            w_pos = num_labels_neg / num_total
            class_weight = torch.stack((1.0 - w_pos, w_pos), dim=0)
            loss = F.cross_entropy(
                out, label, weight=class_weight, ignore_index=self.ignore_index, reduction="none"
            )
        else:
            loss = F.cross_entropy(
                out,
                label,
                weight=self.class_weight,
                ignore_index=self.ignore_index,
                reduction="none",
            )
        if reduction == "mean":
            n_valid = (label != self.ignore_index).sum()
            return (loss.sum() / max(n_valid, 1)).float()
        if reduction == "sum":
            return loss.sum()
        if reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction '{reduction}'.")


class BalancedBinaryCrossEntropyLoss(nn.Module):
    """Balanced binary cross entropy loss with ignore regions."""

    def __init__(self, pos_weight=None, ignore_index=255):
        super().__init__()
        self.pos_weight = pos_weight
        self.ignore_index = ignore_index

    def forward(self, output, label, reduction: str = "mean"):
        mask = label != self.ignore_index
        masked_label = torch.masked_select(label, mask)
        masked_output = torch.masked_select(output, mask)

        if self.pos_weight is None:
            num_labels_neg = torch.sum(1.0 - masked_label)
            num_total = torch.numel(masked_label)
            w = num_labels_neg / num_total
            if w == 1.0:
                return torch.tensor(0.0, device=output.device, dtype=output.dtype)
            pos_weight = w / (1.0 - w)
        else:
            pos_weight = torch.as_tensor(self.pos_weight, device=output.device)

        loss = F.binary_cross_entropy_with_logits(
            masked_output,
            masked_label,
            pos_weight=pos_weight,
            reduction=reduction,
        )
        return loss


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, bottom):
        qn = torch.norm(bottom, p=2, dim=1).unsqueeze(dim=1) + 1e-12
        return bottom.div(qn)


class NormalsLoss(Module):
    """L1/L2 loss with optional normalization and ignore labels."""

    def __init__(self, size_average=True, normalize=False, norm=1):
        super().__init__()

        self.size_average = size_average
        if normalize:
            self.normalize = Normalize()
        else:
            self.normalize = None

        if norm == 1:
            self.loss_func = F.l1_loss
        elif norm == 2:
            self.loss_func = F.mse_loss
        else:
            raise NotImplementedError

    def forward(self, out, label, ignore_label=255):
        assert not label.requires_grad
        mask = label != ignore_label
        n_valid = torch.sum(mask).item()

        if self.normalize is not None:
            out_norm = self.normalize(out)
            loss = self.loss_func(
                torch.masked_select(out_norm, mask),
                torch.masked_select(label, mask),
                reduction="sum",
            )
        else:
            loss = self.loss_func(
                torch.masked_select(out, mask),
                torch.masked_select(label, mask),
                reduction="sum",
            )

        if self.size_average:
            if ignore_label:
                return torch.div(loss, max(n_valid, 1e-6))
            return torch.div(loss, float(np.prod(label.size())))
        return loss


class L1Loss(nn.Module):
    """L1 loss with optional normalization and ignore regions."""

    def __init__(self, normalize=False, ignore_index=255):
        super().__init__()
        self.normalize = normalize
        self.ignore_index = ignore_index

    def forward(self, out, label, reduction: str = "mean"):
        if self.normalize:
            out = F.normalize(out, p=2, dim=1)

        mask = (label != self.ignore_index).all(dim=1, keepdim=True) if label.ndim == out.ndim else (
            label != self.ignore_index
        )
        n_valid = torch.sum(mask).item()
        masked_out = torch.masked_select(out, mask)
        masked_label = torch.masked_select(label, mask)
        if reduction == "mean":
            return F.l1_loss(masked_out, masked_label, reduction="sum") / max(n_valid, 1)
        if reduction == "sum":
            return F.l1_loss(masked_out, masked_label, reduction="sum")
        if reduction == "none":
            return F.l1_loss(masked_out, masked_label, reduction="none")
        raise ValueError(f"Unsupported reduction '{reduction}'.")


__all__ = [
    "BalancedBinaryCrossEntropyLoss",
    "CrossEntropyLoss",
    "L1Loss",
    "NormalsLoss",
    "Normalize",
]
