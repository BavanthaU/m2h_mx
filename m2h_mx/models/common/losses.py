import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

# --- 1. Task-Specific Losses ---

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=255):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        
        valid_mask = targets != self.ignore_index
        targets = targets[valid_mask]
        probs = probs.permute(0, 2, 3, 1).reshape(-1, probs.shape[1])[valid_mask.reshape(-1)]

        targets_one_hot = F.one_hot(targets, num_classes=logits.shape[1]).float()
        
        iflat = probs.flatten(1)
        tflat = targets_one_hot.flatten(1)
        
        intersection = (iflat * tflat).sum(1)
        return 1 - ((2. * intersection + self.smooth) / (iflat.sum(1) + tflat.sum(1) + self.smooth)).mean()

class CombinedSegLoss(nn.Module):
    def __init__(self, dice_weight=0.5, ce_weight=0.5, ignore_index=255):
        super().__init__()
        self.dice_loss = DiceLoss(ignore_index=ignore_index)
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        
    def forward(self, preds, targets):
        # Squeeze the channel dimension for both CE and Dice loss
        targets_squeezed = targets.squeeze(1)
        if targets_squeezed.numel() == 0:
            return preds.new_tensor(0.0)
        if not torch.isfinite(preds).all() or not torch.isfinite(targets_squeezed).all():
            return preds.new_tensor(0.0)
        L_dice = self.dice_loss(preds, targets_squeezed)
        L_ce = self.ce_loss(preds, targets_squeezed)
        return self.dice_weight * L_dice + self.ce_weight * L_ce

class SILogRMSELoss(nn.Module):
    def __init__(self, ignore_index=255, min_depth=0.1, max_depth=10.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.min_depth = min_depth
        self.max_depth = max_depth

    def forward(self, pred, target, weight: torch.Tensor | None = None):
        # Normalize prediction shape to (B, H, W)
        if pred.dim() == 4:
            if pred.size(1) != 1:
                pred = pred[:, 0:1]
            pred = pred.squeeze(1)
        elif pred.dim() == 2:
            pred = pred.unsqueeze(0)
        # Normalize target shape to (B, H, W)
        if target.dim() == 4:
            if target.size(1) != 1:
                target = target[:, 0:1]
            target = target.squeeze(1)
        elif target.dim() == 2:
            target = target.unsqueeze(0)
        valid_mask = (target != self.ignore_index) & (target > 0)
        if weight is not None:
            # ensure weight broadcastable to pred/target
            if weight.dim() == 4 and weight.size(1) != 1:
                weight = weight[:, :1]
            if weight.shape[-2:] != target.shape[-2:]:
                weight = F.interpolate(weight, size=target.shape[-2:], mode="bilinear", align_corners=False)
            if weight.dim() == 4:
                weight = weight.squeeze(1)
            elif weight.dim() == 2:
                weight = weight.unsqueeze(0)
            if weight.shape != target.shape and weight.size(0) == 1 and target.size(0) > 1:
                weight = weight.expand(target.shape[0], -1, -1)
            weight = weight.to(target.device)
            valid_mask = valid_mask & (weight > 0)
        # Ensure masks/pred/target shapes align
        if valid_mask.shape != pred.shape and valid_mask.dim() == pred.dim() + 1:
            # e.g., channel dimension present; collapse with any()
            valid_mask = valid_mask.any(dim=1)
        elif valid_mask.shape != pred.shape and valid_mask.dim() > pred.dim():
            valid_mask = valid_mask.view(pred.shape)
        valid_mask = valid_mask.bool()
        if valid_mask.sum() == 0:
            return pred.new_tensor(0.0)
        pred = pred[valid_mask]
        target = target[valid_mask]
        w = weight[valid_mask] if weight is not None else None
        pred = torch.clamp(pred, min=self.min_depth, max=self.max_depth)
        target = torch.clamp(target, min=self.min_depth, max=self.max_depth)
        log_diff = torch.log(pred) - torch.log(target)
        if w is not None:
            log_diff = log_diff * w
        if torch.isnan(log_diff).any() or torch.isinf(log_diff).any():
            return pred.new_tensor(0.0)
        mean_log = torch.mean(log_diff)
        return torch.sqrt(torch.mean(log_diff ** 2) - 0.85 * (mean_log ** 2))

class CosineSimilarityLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets, mask=None):
        if mask is not None:
            preds = preds * mask
            targets = targets * mask
        # L2-normalize the vectors
        preds = F.normalize(preds, p=2, dim=1)
        targets = F.normalize(targets, p=2, dim=1)
        loss = 1 - F.cosine_similarity(preds, targets, dim=1)
        return loss.mean()

class BCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, pred, target):
        return self.loss(pred, target)

class FocalLoss(nn.Module):
    """Focal Loss for binary classification tasks with class imbalance."""
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - p_t)**self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# --- 2. SOTA Loss Balancer: Uncertainty Weighting ---
class UncertaintyLoss(nn.Module):
    def __init__(self, num_tasks=4):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        # Define a reasonable range for log_vars to prevent numerical instability
        # If log_var is -5, precision is exp(5) ~ 148.
        # If log_var is 5, precision is exp(-5) ~ 0.0067.
        self.log_var_lower_bound = -5.0
        self.log_var_upper_bound = 5.0

    def forward(self, losses: Dict[str, torch.Tensor]):
        total_loss = 0
        balanced_losses = {}
        # Sort by key to ensure consistent ordering
        sorted_losses = sorted(losses.items(), key=lambda item: item[0])

        for i, (task_name, loss) in enumerate(sorted_losses):
            if i >= self.log_vars.numel():
                # Fallback: if we have more losses than log vars, add unweighted
                total_loss = total_loss + loss
                balanced_losses[task_name] = loss
                continue
            # Clamp log_vars to prevent extreme values
            clamped_log_var = torch.clamp(self.log_vars[i], self.log_var_lower_bound, self.log_var_upper_bound)

            is_regression = 'depth' in task_name or 'normals' in task_name
            if is_regression:
                weighted_loss = torch.exp(-clamped_log_var) * loss * 0.5 + 0.5 * clamped_log_var
            else:
                weighted_loss = torch.exp(-clamped_log_var) * loss + clamped_log_var

            total_loss += weighted_loss
            balanced_losses[task_name] = weighted_loss

        return total_loss, balanced_losses

# --- 3. Geometric Consistency Loss  ---
def geometric_consistency_loss(pred_depth, pred_normals, mask=None):
    # Calculate normals from the predicted depth map
    B, C, H, W = pred_depth.shape
    zy, zx = torch.gradient(pred_depth.squeeze(1), dim=(1, 2))
    
    # n = [-zx, -zy, 1.0] (assuming pinhole camera, f=1)
    derived_normals = torch.cat(
        [-zx.unsqueeze(1), -zy.unsqueeze(1), torch.ones_like(pred_depth)], 
        dim=1
    )
    derived_normals = F.normalize(derived_normals, p=2, dim=1)
    
    # Calculate cosine similarity loss
    loss = 1 - F.cosine_similarity(pred_normals, derived_normals, dim=1)
    
    if mask is not None:
        loss = loss * mask.squeeze(1)
        return loss.sum() / (mask.sum() + 1e-8)
    
    return loss.mean()


def depth_edge_alignment_loss(pred_depth: torch.Tensor, edge_logits: torch.Tensor, ignore_mask: torch.Tensor | None = None, tau: float = 0.05, eps: float = 1e-6) -> torch.Tensor:
    if pred_depth.dim() == 3:
        depth = pred_depth.unsqueeze(1)  # Expand (B,H,W) depth to (B,1,H,W) for channel-aware ops.
    else:
        depth = pred_depth  # Already channelized depth tensor.
    if depth.size(1) != 1:
        depth = depth[:, :1]  # Use primary depth channel to mirror v3 behavior.
    if edge_logits.dim() == 3:
        edges = edge_logits.unsqueeze(1)  # Expand edge logits to (B,1,H,W) if channel is missing.
    else:
        edges = edge_logits  # Preserve provided edge logits shape.
    if edges.size(1) != 1:
        edges = edges[:, :1]  # Use first edge channel to keep loss consistent.
    edge_prob = torch.sigmoid(edges)  # Convert logits to probabilities for soft weighting.
    gx = torch.abs(depth[:, :, :, 1:] - depth[:, :, :, :-1])  # Finite differences along width.
    gy = torch.abs(depth[:, :, 1:, :] - depth[:, :, :-1, :])  # Finite differences along height.
    gx = F.pad(gx, (0, 1, 0, 0))  # Pad to recover original spatial size after slicing x-axis.
    gy = F.pad(gy, (0, 0, 0, 1))  # Pad to recover original spatial size after slicing y-axis.
    grad_mag = torch.clamp(gx + gy, min=0.0)  # Combine gradients and clamp to non-negative values.
    grad_mag = grad_mag / (grad_mag.mean(dim=(2, 3), keepdim=True) + eps)  # Normalize per-sample to make loss scale-free.
    grad_mag = torch.clamp(grad_mag, min=0.0, max=1.0)  # Keep normalized gradients bounded for stability.
    if ignore_mask is not None:
        mask = ignore_mask  # Preserve caller-provided mask reference.
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)  # Align mask to (B,1,H,W) for safe broadcast.
        mask = mask.float()  # Cast to float for multiplication.
        grad_mag = grad_mag * mask  # Zero-out ignored positions in gradient map.
        edge_prob = edge_prob * mask  # Zero-out ignored positions in edge weights.
        valid = mask.sum().clamp_min(1.0)  # Use valid-pixel count to keep loss scale invariant to mask size.
        term1 = (grad_mag * (1.0 - edge_prob)).sum() / valid  # Mask-aware mean over valid pixels.
        term2 = (F.relu(tau - grad_mag) * edge_prob).sum() / valid  # Mask-aware mean over valid pixels.
    else:
        term1 = (grad_mag * (1.0 - edge_prob)).mean()  # Penalize strong depth edges without matching edge probability.
        term2 = (F.relu(tau - grad_mag) * edge_prob).mean()  # Penalize weak depth gradients where edges are predicted.
    loss = term1 + term2  # Combine complementary penalties into one scalar.
    return loss  # Return final depth-edge alignment loss.


def semseg_edge_entropy_loss(semseg_logits: torch.Tensor, edge_logits: torch.Tensor, ignore_mask: torch.Tensor | None = None, eps: float = 1e-8, edge_threshold: float | None = None) -> torch.Tensor:
    if edge_logits.dim() == 3:
        edges = edge_logits.unsqueeze(1)  # Expand (B,H,W) to (B,1,H,W) for consistent broadcasting.
    else:
        edges = edge_logits  # Already channelized edges.
    if edges.size(1) != 1:
        edges = edges[:, :1]  # Use first channel to stay aligned with single-edge training targets.
    edge_probs = torch.sigmoid(edges).detach()  # Convert to probabilities and stop gradients into edge head.
    if edge_threshold is not None:
        edge_probs = (edge_probs > edge_threshold).float()  # Optionally harden edges to a binary mask.
    probs = torch.softmax(semseg_logits, dim=1)  # Convert semantic logits to probabilities.
    entropy = -(probs * torch.log(probs + eps)).sum(dim=1, keepdim=True)  # Per-pixel entropy across classes.
    entropy = entropy / max(math.log(float(probs.shape[1])), eps)  # Normalize by log(C) to bound entropy to [0,1].
    if ignore_mask is not None:
        mask = ignore_mask  # Preserve caller mask handle.
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)  # Align mask to (B,1,H,W) when provided as (B,H,W).
        mask = mask.float()  # Cast for safe multiplication.
        entropy = entropy * mask  # Drop ignored pixels from entropy contribution.
        edge_probs = edge_probs * mask  # Drop ignored pixels from edge weighting.
        valid = mask.sum().clamp_min(1.0)  # Keep scale stable regardless of masked area.
        loss = (entropy * edge_probs).sum() / valid  # Mean over valid pixels only.
    else:
        loss = (entropy * edge_probs).mean()  # Focus entropy suppression near predicted edges.
    return loss  # Return edge-aware semantic entropy loss.
