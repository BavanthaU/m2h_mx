"""Task-balancing utilities (uncertainty weighting)."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn


class BalancedMultitaskCriterion(nn.Module):
    """Wraps an existing criterion with learnable uncertainty-based task weights."""

    def __init__(self, base_criterion: nn.Module, task_names: List[str]) -> None:
        super().__init__()
        self.base = base_criterion
        self.task_names = list(task_names)
        self.log_vars = nn.Parameter(torch.zeros(len(self.task_names)))

    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        loss_dict: Dict[str, torch.Tensor] = self.base(*args, **kwargs)
        dtype = None
        for task in self.task_names:
            if task in loss_dict:
                dtype = loss_dict[task].dtype
                break
        balanced_total = torch.zeros(1, device=self.log_vars.device, dtype=dtype or torch.float32)
        for idx, task in enumerate(self.task_names):
            if task not in loss_dict:
                continue
            weight = torch.exp(-self.log_vars[idx])
            # See "Multi-Task Learning Using Uncertainty to Weigh Losses" (Kendall et al.)
            balanced_loss = weight * loss_dict[task] + self.log_vars[idx]
            loss_dict[f"{task}_balanced"] = balanced_loss.detach()
            balanced_total = balanced_total + balanced_loss
        loss_dict["total_uncertainty"] = balanced_total.detach()
        loss_dict["total"] = balanced_total
        return loss_dict
