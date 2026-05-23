"""Consistency losses that encourage cross-task agreement."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sobel_kernels(device, dtype):
    kernel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], device=device, dtype=dtype)
    kernel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], device=device, dtype=dtype)
    return kernel_x.view(1, 1, 3, 3), kernel_y.view(1, 1, 3, 3)


def gradient_magnitude(tensor: torch.Tensor) -> torch.Tensor:
    kernel_x, kernel_y = _sobel_kernels(tensor.device, tensor.dtype)
    channels = tensor.shape[1]
    weight_x = kernel_x.repeat(channels, 1, 1, 1)
    weight_y = kernel_y.repeat(channels, 1, 1, 1)
    grad_x = F.conv2d(tensor, weight_x, padding=1, groups=channels)
    grad_y = F.conv2d(tensor, weight_y, padding=1, groups=channels)
    magnitude = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)
    return magnitude


class ConsistencyLossWrapper(nn.Module):
    """Adds depth-edge and semantic-normal consistency losses atop multitask losses."""

    def __init__(
        self,
        base: nn.Module,
        *,
        depth_edge_weight: float = 0.0,
        sem_normals_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.depth_edge_weight = depth_edge_weight
        self.sem_normals_weight = sem_normals_weight

    def forward(self, pred, gt, tasks) -> Dict[str, torch.Tensor]:
        loss_dict = self.base(pred, gt, tasks)

        if self.depth_edge_weight > 0 and "depth" in pred and "edge" in pred:
            depth = pred["depth"]
            edge = pred["edge"]
            depth_grad = gradient_magnitude(depth)
            edge_prob = torch.sigmoid(edge)
            depth_edge_loss = F.l1_loss(edge_prob, torch.sigmoid(depth_grad))
            loss_dict["depth_edge_consistency"] = depth_edge_loss
            loss_dict["total"] = loss_dict["total"] + self.depth_edge_weight * depth_edge_loss

        if self.sem_normals_weight > 0 and "semseg" in pred and "normals" in pred:
            semseg = pred["semseg"]
            normals = pred["normals"]
            sem_probs = torch.softmax(semseg, dim=1)
            top_prob = sem_probs.max(dim=1, keepdim=True).values
            sem_boundary = gradient_magnitude(top_prob)
            normals_variation = gradient_magnitude(normals)
            sem_boundary = sem_boundary.repeat(1, normals_variation.shape[1], 1, 1)
            sem_normals_loss = F.l1_loss(
                torch.tanh(normals_variation),
                torch.tanh(sem_boundary),
            )
            loss_dict["sem_normals_consistency"] = sem_normals_loss
            loss_dict["total"] = loss_dict["total"] + self.sem_normals_weight * sem_normals_loss

        return loss_dict

    def update_weights(self, new_weights: dict[str, float]) -> None:
        if hasattr(self.base, "update_weights"):
            self.base.update_weights(new_weights)
