from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from m2h_mx.models.m2h_mx_v3.backbone import HFA_Adapter_V3
from m2h_mx.models.m2h_mx_v3.decoder import MXDecoder
from m2h_mx.models.m2h_mx_v3.heads import SimpleSegmentationHead, BinDepthHead, CrossTaskMixer
from m2h_mx.models.common.losses import (
    CombinedSegLoss,
    SILogRMSELoss,
    UncertaintyLoss,
)


class LocalWindowAttention(nn.Module):
    """Tiny local attention over 3x3 patches for refinement."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = q.view(B, self.heads, C // self.heads, H * W).transpose(2, 3)  # B, heads, HW, dim_head
        k_unfold = F.unfold(k, kernel_size=3, padding=1)  # B, C*9, HW
        v_unfold = F.unfold(v, kernel_size=3, padding=1)
        k_unfold = k_unfold.view(B, self.heads, C // self.heads * 9, H * W).transpose(2, 3)  # B, heads, HW, 9*dim_head
        v_unfold = v_unfold.view(B, self.heads, C // self.heads * 9, H * W).transpose(2, 3)
        dim_h = C // self.heads
        k_unfold = k_unfold.view(B, self.heads, H * W, 9, dim_h)
        v_unfold = v_unfold.view(B, self.heads, H * W, 9, dim_h)
        q = q.unsqueeze(3)  # B, heads, HW, 1, dim_h
        attn = (q * k_unfold * self.scale).sum(-1)  # B, heads, HW, 9
        attn = torch.softmax(attn, dim=-1)
        out = (attn.unsqueeze(-1) * v_unfold).sum(-2)  # B, heads, HW, dim_h
        out = out.transpose(2, 3).contiguous().view(B, C, H, W)
        return self.out_proj(out)


class TemporalAligner(nn.Module):
    """Lightweight flow + confidence with local attention refinement."""

    def __init__(self, channels: int, hidden: int = 128, max_offset: float = 8.0):
        super().__init__()
        in_ch = channels * 2 + 1  # add cost hint channel
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )
        self.local_attn = LocalWindowAttention(hidden, heads=4)
        self.flow_head = nn.Conv2d(hidden, 2, kernel_size=3, padding=1)
        self.mask_head = nn.Conv2d(hidden, 1, kernel_size=3, padding=1)
        self.max_offset = max_offset

    @staticmethod
    def _cost_map(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_n = F.normalize(src, dim=1, eps=1e-6)
        tgt_n = F.normalize(tgt, dim=1, eps=1e-6)
        return (src_n * tgt_n).sum(dim=1, keepdim=True)

    def forward(self, feat_src: torch.Tensor, feat_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if feat_src.shape[-2:] != feat_tgt.shape[-2:]:
            feat_src = F.interpolate(feat_src, size=feat_tgt.shape[-2:], mode="bilinear", align_corners=False)
        cost = self._cost_map(feat_src, feat_tgt)
        fused = torch.cat([feat_src, feat_tgt, cost], dim=1)
        enc = self.encoder(fused)
        enc = enc + self.local_attn(enc)
        flow = torch.tanh(self.flow_head(enc)) * self.max_offset
        mask = torch.sigmoid(self.mask_head(enc))
        return flow, mask


@dataclass
class M2H_MX_V31_Config:
    """Config for M2H-MX v3.1 (semseg + depth only)."""

    backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    backbone_type: str = "dinov3"
    backbone_id: str | None = None
    backbone_weights_path: str | None = None
    freeze_backbone: bool = True
    decoder_dim: int = 256
    num_seg_classes: int = 40
    ltc_window_size: int = 4
    min_depth: float = 0.1
    max_depth: float = 8.0
    depth_bins: int = 64
    hm_d_state: int = 32
    hm_drop_path: float = 0.1
    gtf_extra_levels: int = 1
    train_last_n_blocks: int = 1
    intermediate_layer_indices: List[int] | None = None
    num_register_tokens: int = 4
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    aux_weights: Dict[str, float] = field(
        default_factory=lambda: {"semseg": 0.3, "depth": 0.3}
    )
    use_uncertainty: bool = True
    task_weights: Dict[str, float] | None = None
    depth_scale_weight: float = 0.0
    depth_coarse_weight: float = 0.0
    depth_offset_weight: float = 0.0
    depth_bin_weight: float = 0.0


class DINO_M2H_MX_V31(nn.Module):
    """M2H-MX v3.1 simplified to semantics + depth tasks."""

    outputs_are_structured = True

    def __init__(self, cfg: M2H_MX_V31_Config, num_seg_classes: int):
        super().__init__()
        self.cfg = cfg
        self.num_tasks = 2  # semseg, depth
        self.expects_batch_dict = True
        self.min_depth = cfg.min_depth
        self.max_depth = cfg.max_depth

        self.hfa_adapter = HFA_Adapter_V3(
            model_name=cfg.backbone_name,
            backbone_type=cfg.backbone_type,
            backbone_id=cfg.backbone_id,
            backbone_weights_path=cfg.backbone_weights_path,
            freeze_backbone=cfg.freeze_backbone,
            decoder_dim=cfg.decoder_dim,
            intermediate_layer_indices=cfg.intermediate_layer_indices,
            train_last_n_blocks=cfg.train_last_n_blocks,
            use_lora=cfg.use_lora,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            num_register_tokens=cfg.num_register_tokens,
        )

        self.decoder = MXDecoder(
            num_scales=len(self.hfa_adapter.layer_indices),
            decoder_dim=cfg.decoder_dim,
            num_tasks=self.num_tasks,
            ltc_window_size=cfg.ltc_window_size,
            hm_d_state=cfg.hm_d_state,
            hm_drop_path=cfg.hm_drop_path,
            gtf_extra_levels=cfg.gtf_extra_levels,
        )

        self.segmentation_head = SimpleSegmentationHead(
            decoder_dim=cfg.decoder_dim,
            num_classes=num_seg_classes,
            num_scales=self.decoder.num_scales,
            extra_refine_blocks=1,
            use_context=True,
            boundary_threshold=None,
        )
        # Limit cross-task mixing to depth only (no normals/edge tasks in v3.1).
        self.segmentation_head.task_mixer = CrossTaskMixer(cfg.decoder_dim, context_tasks=("depth",))
        self.depth_head = BinDepthHead(
            decoder_dim=cfg.decoder_dim,
            num_scales=self.decoder.num_scales,
            extra_refine_blocks=1,
            min_depth=cfg.min_depth,
            max_depth=cfg.max_depth,
            n_bins=cfg.depth_bins,
        )
        # Depth head should only mix with semantics in this two-task setup.
        self.depth_head.context_mixer = CrossTaskMixer(cfg.decoder_dim, context_tasks=("semseg",))

        self.seg_loss = CombinedSegLoss()
        self.depth_loss = SILogRMSELoss(min_depth=self.min_depth, max_depth=self.max_depth)
        self.loss_balancer = UncertaintyLoss(num_tasks=self.num_tasks)
        self.aux_weights = cfg.aux_weights
        self.depth_scale_weight = cfg.depth_scale_weight
        self.depth_coarse_weight = cfg.depth_coarse_weight
        self.depth_offset_weight = cfg.depth_offset_weight
        self.depth_bin_weight = cfg.depth_bin_weight
        self.depth_bins = cfg.depth_bins
        self.use_uncertainty = bool(cfg.use_uncertainty)
        self.task_weights = cfg.task_weights or {}
        self.temporal_aligner = TemporalAligner(cfg.decoder_dim)

    def _collect_task_context(self, decoder_outputs: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Gather highest-resolution decoder features for each task."""
        context: Dict[str, torch.Tensor] = {}
        task_map = {"semseg": "task_0", "depth": "task_1"}
        for name, key in task_map.items():
            feats = decoder_outputs.get(key)
            if isinstance(feats, (list, tuple)) and feats:
                context[name] = feats[0]
        return context

    def format_outputs_for_tasks(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        formatted = {
            "semseg": outputs.get("semseg"),
            "depth": outputs.get("depth"),
        }
        if "aux" in outputs:
            formatted["aux"] = outputs["aux"]
        return formatted

    def forward(self, batch: dict) -> dict:
        # batch["images"]: B x 3 x H x W
        # returns dict with:
        #   pred["semseg"]: B x K x H_out x W_out
        #   pred["depth"]:  B x 1 x H_out x W_out
        #   pred["aux"]: optional auxiliary outputs (training only)
        feature_pyramid, register_tokens = self.hfa_adapter(batch["images"])
        decoder_outputs = self.decoder(feature_pyramid, register_tokens)
        task_context = self._collect_task_context(decoder_outputs)

        return_aux = self.training
        if return_aux:
            (pred_seg, aux_seg), seg_features = self.segmentation_head(
                decoder_outputs["task_0"],
                return_aux=True,
                context_maps=task_context,
                return_context=True,
            )
            task_context["semseg"] = seg_features
            (depth_outputs, aux_depth), depth_features = self.depth_head(
                decoder_outputs["task_1"],
                return_aux=True,
                context_maps=task_context,
                return_context=True,
            )
            pred_depth = depth_outputs["depth"]
            task_context["depth"] = depth_features
        else:
            pred_seg, seg_features = self.segmentation_head(
                decoder_outputs["task_0"],
                return_aux=False,
                context_maps=task_context,
                return_context=True,
            )
            task_context["semseg"] = seg_features
            depth_outputs, depth_features = self.depth_head(
                decoder_outputs["task_1"],
                return_aux=False,
                context_maps=task_context,
                return_context=True,
            )
            pred_depth = depth_outputs["depth"]
            task_context["depth"] = depth_features
            aux_seg = aux_depth = []

        aux_dict = {}
        if return_aux:
            aux_dict = {
                "semseg": aux_seg,
                "depth": aux_depth,
            }

        pred = {"semseg": pred_seg, "depth": pred_depth}
        # Use depth gradients as pseudo-edges to sharpen semantic boundaries.
        pseudo_edge = self._pseudo_edge_from_depth(pred_depth.detach())
        if pseudo_edge is not None:
            pred_seg = self.segmentation_head.refine_with_edges(pred_seg, pseudo_edge)
            pred["semseg"] = pred_seg
        depth_coarse = depth_outputs.get("coarse")
        depth_offset = depth_outputs.get("offset")
        depth_bin_logits = depth_outputs.get("bin_logits")
        depth_bin_edges = depth_outputs.get("bin_edges")
        if depth_coarse is not None:
            pred["depth_coarse"] = depth_coarse
        if depth_offset is not None:
            pred["depth_offset"] = depth_offset
        if depth_bin_logits is not None:
            pred["depth_bin_logits"] = depth_bin_logits
        if depth_bin_edges is not None:
            pred["depth_bin_edges"] = depth_bin_edges
        if aux_dict:
            pred["aux"] = aux_dict
        features = {"semseg": task_context.get("semseg"), "depth": task_context.get("depth")}
        return {"pred": pred, "feat": features}

    def _aux_losses(self, aux_preds: List[torch.Tensor], target: torch.Tensor, criterion, weight: float) -> torch.Tensor:
        if not aux_preds or weight <= 0 or target is None:
            return torch.tensor(0.0, device=self.loss_balancer.log_vars.device)
        return sum(criterion(p, target) * weight for p in aux_preds)

    @staticmethod
    def _pseudo_edge_from_depth(depth: torch.Tensor) -> torch.Tensor | None:
        if depth is None:
            return None
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        gx = torch.abs(depth[:, :, :, 1:] - depth[:, :, :, :-1])
        gy = torch.abs(depth[:, :, 1:, :] - depth[:, :, :-1, :])
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = F.pad(gy, (0, 0, 0, 1))
        grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        norm = grad.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        grad = grad / norm
        return grad

    def compute_losses(self, outputs: dict, targets: dict) -> dict:
        task_losses: Dict[str, torch.Tensor] = {}
        all_losses: Dict[str, float | torch.Tensor] = {}
        aux = outputs.get("aux", {})

        # Segmentation
        main_seg = outputs.get("semseg")
        seg_loss = (
            self.seg_loss(main_seg, targets["semseg"]) if "semseg" in outputs and "semseg" in targets else torch.tensor(0.0, device=self.loss_balancer.log_vars.device)
        )
        seg_loss = seg_loss + self._aux_losses(aux.get("semseg", []), targets.get("semseg"), self.seg_loss, self.aux_weights.get("semseg", 0.0))
        task_losses["semseg"] = seg_loss

        # Depth
        depth_loss = (
            self.depth_loss(outputs["depth"], targets["depth"]) if "depth" in outputs and "depth" in targets else torch.tensor(0.0, device=self.loss_balancer.log_vars.device)
        )
        depth_loss = depth_loss + self._aux_losses(aux.get("depth", []), targets.get("depth"), self.depth_loss, self.aux_weights.get("depth", 0.0))
        if self.depth_scale_weight > 0 and "depth" in outputs and "depth" in targets:
            l1_loss = F.l1_loss(outputs["depth"], targets["depth"])
            depth_loss = depth_loss + l1_loss * self.depth_scale_weight
        coarse_pred = outputs.get("depth_coarse")
        if coarse_pred is not None and "depth" in targets and self.depth_coarse_weight > 0:
            coarse_loss = F.l1_loss(coarse_pred, targets["depth"])
            depth_loss = depth_loss + coarse_loss * self.depth_coarse_weight
        offset_pred = outputs.get("depth_offset")
        if (
            offset_pred is not None
            and coarse_pred is not None
            and "depth" in targets
            and self.depth_offset_weight > 0
        ):
            residual_target = targets["depth"] - coarse_pred.detach()
            offset_loss = F.l1_loss(offset_pred, residual_target)
            depth_loss = depth_loss + offset_loss * self.depth_offset_weight
        bin_logits = outputs.get("depth_bin_logits")
        bin_edges = outputs.get("depth_bin_edges")
        if (
            bin_logits is not None
            and bin_edges is not None
            and "depth" in targets
            and self.depth_bin_weight > 0
        ):
            target_depth = targets["depth"]
            logits_h, logits_w = bin_logits.shape[-2:]
            resized = F.interpolate(target_depth, size=(logits_h, logits_w), mode="bilinear", align_corners=False)
            resized = resized.squeeze(1)
            mask = (resized > 0).detach()
            if self.min_depth is not None:
                min_d = self.min_depth
            else:
                finite = resized[mask]
                min_d = float(finite.min().item()) if finite.numel() > 0 else 0.0
            if self.max_depth is not None:
                max_d = self.max_depth
            else:
                finite = resized[mask]
                max_d = float(finite.max().item()) if finite.numel() > 0 else min_d + 1.0
            clamped = resized.clamp(min=min_d, max=max_d)
            bin_targets = torch.zeros_like(clamped, dtype=torch.long)
            for b in range(clamped.shape[0]):
                edges_b = bin_edges[b]
                flat = clamped[b].flatten()
                idx = torch.bucketize(flat, edges_b)
                idx = torch.clamp(idx, max=self.depth_bins - 1)
                bin_targets[b] = idx.view_as(clamped[b])
            log_probs = F.log_softmax(bin_logits, dim=1)
            nll = F.nll_loss(log_probs, bin_targets, reduction="none")
            masked = nll * mask.float()
            denom = mask.float().sum().clamp_min(1.0)
            depth_loss = depth_loss + masked.sum() / denom * self.depth_bin_weight
        task_losses["depth"] = depth_loss

        for task_name, raw_loss in task_losses.items():
            all_losses[f"raw_loss/{task_name}"] = raw_loss.item() if torch.is_tensor(raw_loss) else raw_loss

        raw_total = sum(task_losses.values())
        use_balancer = self.use_uncertainty and self.training
        if use_balancer:
            total_loss, balanced_losses = self.loss_balancer(task_losses)
        else:
            balanced_losses = {}
            total_loss = None
            for task_name, loss in task_losses.items():
                weight = float(self.task_weights.get(task_name, 1.0))
                weighted_loss = loss * weight
                balanced_losses[task_name] = weighted_loss
                total_loss = weighted_loss if total_loss is None else (total_loss + weighted_loss)
            if total_loss is None:
                total_loss = raw_total

        # DDP safeguard
        dummy_loss = sum(p.sum() for p in outputs.values() if torch.is_tensor(p)) * 0.0
        total_loss = total_loss + dummy_loss

        all_losses.update({f"loss_{k}": v for k, v in balanced_losses.items()})
        if use_balancer:
            all_losses["total"] = raw_total.sum() if torch.is_tensor(raw_total) else raw_total
            all_losses["total_balanced"] = total_loss.sum() if torch.is_tensor(total_loss) else total_loss
        else:
            all_losses["total"] = total_loss.sum() if torch.is_tensor(total_loss) else total_loss

        if self.training and use_balancer:
            sorted_tasks = sorted(task_losses.keys())
            for i, task_name in enumerate(sorted_tasks):
                all_losses[f"balance/log_var_{task_name}"] = self.loss_balancer.log_vars[i].item()

        return all_losses


__all__ = ["DINO_M2H_MX_V31", "M2H_MX_V31_Config"]
