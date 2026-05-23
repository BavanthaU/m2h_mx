import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from m2h_mx.models.lora_utils import configure_backbone_trainables, inject_lora_adapters


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    remapped: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        remapped[key[7:] if key.startswith("module.") else key] = value
    return remapped


def _extract_state_dict(payload) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict", "weights"):
            maybe = payload.get(key)
            if isinstance(maybe, dict):
                return _strip_module_prefix(maybe)
        tensor_like = {k: v for k, v in payload.items() if torch.is_tensor(v)}
        if tensor_like:
            return _strip_module_prefix(tensor_like)
    if isinstance(payload, dict):
        return _strip_module_prefix(payload)
    raise TypeError("Local backbone checkpoint must be a state-dict-like mapping.")


class HFA_Adapter_V3(nn.Module):
    """Backbone adapter for DINOv3, DINOv2, and ConvNeXt-Large."""

    def __init__(
        self,
        model_name: str,
        decoder_dim: int = 256,
        intermediate_layer_indices: List[int] | None = None,
        train_last_n_blocks: int = 1,
        *,
        use_lora: bool = True,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        num_register_tokens: int | None = None,
        backbone_type: str = "dinov3",
        backbone_id: str | None = None,
        backbone_weights_path: str | None = None,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_type = str(backbone_type).lower()
        if self.backbone_type not in {"dinov3", "dinov2", "convnext"}:
            raise ValueError(f"Unsupported backbone_type '{backbone_type}'. Expected one of dinov3/dinov2/convnext.")

        self.backbone_id = backbone_id
        self.backbone_weights_path = backbone_weights_path
        self.freeze_backbone = bool(freeze_backbone)
        self.train_last_n_blocks = max(int(train_last_n_blocks), 0)
        self.use_lora = bool(use_lora)
        self.decoder_dim = decoder_dim

        self.config = None
        self.backbone: nn.Module
        self.layer_indices: List[int] = []
        self.patch_size = 16
        self.num_register_tokens = int(num_register_tokens or 0)
        self.num_special_tokens = 0
        self.hidden_size = decoder_dim

        source_channels = self._init_backbone(
            model_name=model_name,
            intermediate_layer_indices=intermediate_layer_indices,
            num_register_tokens=num_register_tokens,
            use_lora=use_lora,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )

        self.num_scales = len(self.layer_indices)
        norm = lambda c: nn.GroupNorm(1, c)
        self.projection_layers = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(in_channels, decoder_dim, kernel_size=1), norm(decoder_dim))
                for in_channels in source_channels
            ]
        )
        self.fusion_layers = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1), norm(decoder_dim))
                for _ in self.layer_indices
            ]
        )
        refinement_blocks = max(self.num_scales - 1, 1)
        self.refinement_layers = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1), norm(decoder_dim))
                for _ in range(refinement_blocks)
            ]
        )
        self.register_proj = nn.Linear(self.hidden_size, decoder_dim)

        if self.freeze_backbone:
            self._freeze_backbone_params()
        self.enable_backbone_grad = any(param.requires_grad for param in self.backbone.parameters())

    def _init_backbone(
        self,
        *,
        model_name: str,
        intermediate_layer_indices: List[int] | None,
        num_register_tokens: int | None,
        use_lora: bool,
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
    ) -> List[int]:
        if self.backbone_type == "dinov3":
            return self._init_dinov3(
                model_name=model_name,
                intermediate_layer_indices=intermediate_layer_indices,
                num_register_tokens=num_register_tokens,
                use_lora=use_lora,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
        if self.backbone_type == "dinov2":
            return self._init_dinov2(intermediate_layer_indices=intermediate_layer_indices)
        return self._init_convnext(intermediate_layer_indices=intermediate_layer_indices)

    def _init_dinov3(
        self,
        *,
        model_name: str,
        intermediate_layer_indices: List[int] | None,
        num_register_tokens: int | None,
        use_lora: bool,
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
    ) -> List[int]:
        self.config = AutoConfig.from_pretrained(model_name)
        total_layers = int(getattr(self.config, "num_hidden_layers", 12))
        if intermediate_layer_indices is None:
            intermediate_layer_indices = [
                max(0, total_layers // 4 - 1),
                total_layers // 2,
                total_layers - 3,
                total_layers - 1,
            ]
        indices = sorted(set(int(idx) for idx in intermediate_layer_indices if 0 <= int(idx) < total_layers))
        if not indices:
            warnings.warn(
                "No valid intermediate_layer_indices provided; falling back to evenly spaced layers.",
                stacklevel=2,
            )
            indices = [max(0, total_layers // 4 - 1), total_layers // 2, total_layers - 3, total_layers - 1]
        self.layer_indices = indices

        if self.backbone_weights_path:
            self.backbone = AutoModel.from_config(self.config)
            self._load_local_backbone_weights(self.backbone_weights_path)
        else:
            self.backbone = AutoModel.from_pretrained(model_name)

        if not self.freeze_backbone:
            if bool(use_lora):
                target_modules = (
                    "query",
                    "key",
                    "value",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "fc1",
                    "fc2",
                )
                updated = inject_lora_adapters(
                    self.backbone,
                    target_modules=target_modules,
                    rank=int(lora_rank),
                    alpha=float(lora_alpha),
                    dropout=float(lora_dropout),
                    apply_to_layers=self.train_last_n_blocks,
                )
                if updated == 0:
                    warnings.warn(
                        "LoRA adaptation requested for DINOv3 but no layers matched the target modules.", stacklevel=2
                    )
                configure_backbone_trainables(
                    self.backbone,
                    train_norms=True,
                    norm_patterns=("ln", "norm"),
                    extra_patterns=("lora_",),
                )
            else:
                for param in self.backbone.parameters():
                    param.requires_grad = False
                if self.train_last_n_blocks > 0:
                    self._unfreeze_last_blocks(self.train_last_n_blocks)

        self.patch_size = int(getattr(self.config, "patch_size", 14))
        cfg_register_tokens = int(getattr(self.config, "num_register_tokens", 0))
        if cfg_register_tokens == 0 and num_register_tokens is not None:
            cfg_register_tokens = int(num_register_tokens)
        self.num_register_tokens = cfg_register_tokens
        self.num_special_tokens = 1 + self.num_register_tokens
        self.hidden_size = int(getattr(self.config, "hidden_size", self.decoder_dim))
        return [self.hidden_size for _ in self.layer_indices]

    def _load_torch_hub_dinov2(self, model_id: str, pretrained: bool) -> nn.Module:
        last_exc = None
        for kwargs in ({"pretrained": pretrained}, {}):
            try:
                return torch.hub.load("facebookresearch/dinov2", model_id, **kwargs)
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Failed to load DINOv2 backbone.")

    def _init_dinov2(self, *, intermediate_layer_indices: List[int] | None) -> List[int]:
        model_id = self.backbone_id or "dinov2_vitl14"
        pretrained = self.backbone_weights_path is None
        self.backbone = self._load_torch_hub_dinov2(model_id, pretrained=pretrained)
        if self.backbone_weights_path:
            self._load_local_backbone_weights(self.backbone_weights_path)

        blocks = getattr(self.backbone, "blocks", None)
        total_layers = len(blocks) if isinstance(blocks, (nn.ModuleList, list, tuple)) else 24
        if intermediate_layer_indices is None:
            intermediate_layer_indices = [5, 11, 17, 23]
        indices = sorted(set(int(idx) for idx in intermediate_layer_indices if 0 <= int(idx) < total_layers))
        if not indices:
            raise ValueError("No valid layer indices for DINOv2 backbone.")
        self.layer_indices = indices
        self.patch_size = int(getattr(self.backbone, "patch_size", 14))
        self.num_register_tokens = 0
        self.num_special_tokens = 1
        self.hidden_size = int(getattr(self.backbone, "embed_dim", self.decoder_dim))

        if not self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = True
        return [self.hidden_size for _ in self.layer_indices]

    def _infer_convnext_channels(self, layer_indices: List[int]) -> List[int]:
        channels: Dict[int, int] = {}
        with torch.no_grad():
            x = torch.zeros(1, 3, 64, 64)
            for idx, layer in enumerate(self.backbone.features):
                x = layer(x)
                if idx in layer_indices:
                    channels[idx] = int(x.shape[1])
        missing = [idx for idx in layer_indices if idx not in channels]
        if missing:
            raise RuntimeError(f"Failed to infer ConvNeXt channels for feature indices: {missing}")
        return [channels[idx] for idx in layer_indices]

    def _init_convnext(self, *, intermediate_layer_indices: List[int] | None) -> List[int]:
        from torchvision.models import ConvNeXt_Large_Weights, convnext_large

        if self.backbone_weights_path:
            self.backbone = convnext_large(weights=None)
            self._load_local_backbone_weights(self.backbone_weights_path)
        else:
            self.backbone = convnext_large(weights=ConvNeXt_Large_Weights.DEFAULT)

        total_layers = len(self.backbone.features)
        if intermediate_layer_indices is None:
            intermediate_layer_indices = [1, 3, 5, 7]
        indices = sorted(set(int(idx) for idx in intermediate_layer_indices if 0 <= int(idx) < total_layers))
        if not indices:
            raise ValueError("No valid layer indices for ConvNeXt backbone.")
        self.layer_indices = indices
        self.patch_size = 4
        self.num_register_tokens = 0
        self.num_special_tokens = 0
        channels = self._infer_convnext_channels(self.layer_indices)
        self.hidden_size = channels[-1]

        if not self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = True
        return channels

    def _load_local_backbone_weights(self, path: str) -> None:
        weight_path = Path(path)
        if not weight_path.exists():
            raise FileNotFoundError(f"Local backbone weights not found: {weight_path}")
        payload = torch.load(weight_path, map_location="cpu")
        state_dict = _extract_state_dict(payload)
        missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
        if missing:
            warnings.warn(f"Missing keys when loading local backbone weights: {missing[:8]}", stacklevel=2)
        if unexpected:
            warnings.warn(f"Unexpected keys when loading local backbone weights: {unexpected[:8]}", stacklevel=2)

    def _freeze_backbone_params(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _find_transformer_blocks(self) -> List[nn.Module]:
        candidates = []
        if hasattr(self.backbone, "encoder"):
            candidates.append(self.backbone.encoder)
        candidates.append(self.backbone)
        for module in candidates:
            for attr in ("layers", "layer", "blocks", "block"):
                blocks = getattr(module, attr, None)
                if isinstance(blocks, (nn.ModuleList, list, tuple)):
                    return list(blocks)
        return []

    def _unfreeze_last_blocks(self, num_blocks: int) -> None:
        blocks = self._find_transformer_blocks()
        if not blocks:
            return
        for block in blocks[-num_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    def _reassemble_tokens(self, tokens: torch.Tensor, patch_res: Tuple[int, int]) -> torch.Tensor:
        bsz, token_count, channels = tokens.shape
        height, width = patch_res
        if token_count != height * width:
            side = int(token_count**0.5)
            height = side
            width = side
        return tokens.permute(0, 2, 1).reshape(bsz, channels, height, width)

    def _build_feature_pyramid(self, projected_features: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        fused_features = []
        fused_p = self.fusion_layers[-1](projected_features[-1])
        fused_features.append(fused_p)

        for i in range(self.num_scales - 2, -1, -1):
            upsampled_map = F.interpolate(
                fused_features[-1], size=projected_features[i].shape[-2:], mode="bilinear", align_corners=False
            )
            fused_map = self.fusion_layers[i](projected_features[i] + upsampled_map)
            fused_features.append(fused_map)

        fused_features.reverse()

        p4 = fused_features[-1]
        pooled = F.max_pool2d(p4, kernel_size=2, stride=2)
        p5 = self.refinement_layers[-1](pooled)

        p3 = self.refinement_layers[0](F.interpolate(p4, scale_factor=2, mode="bilinear", align_corners=False))
        if len(self.refinement_layers) > 1:
            p2 = self.refinement_layers[1](F.interpolate(p3, scale_factor=2, mode="bilinear", align_corners=False))
        else:
            p2 = p3

        return {"p2": p2, "p3": p3, "p4": p4, "p5": p5}

    def _align_pyramid_to_image(
        self, pyramid: Dict[str, torch.Tensor], image_hw: Tuple[int, int]
    ) -> Dict[str, torch.Tensor]:
        height, width = image_hw
        target_sizes = {
            "p2": (max(1, height // 4), max(1, width // 4)),
            "p3": (max(1, height // 8), max(1, width // 8)),
            "p4": (max(1, height // 16), max(1, width // 16)),
            "p5": (max(1, height // 32), max(1, width // 32)),
        }
        aligned: Dict[str, torch.Tensor] = {}
        for key, feat in pyramid.items():
            target = target_sizes.get(key, feat.shape[-2:])
            if feat.shape[-2:] != target:
                aligned[key] = F.interpolate(feat, size=target, mode="bilinear", align_corners=False)
            else:
                aligned[key] = feat
        return aligned

    def _forward_dinov3(self, image: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        outputs = self.backbone(image, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states[1:]
        patch_res_h = max(1, image.shape[2] // self.patch_size)
        patch_res_w = max(1, image.shape[3] // self.patch_size)
        patch_res = (patch_res_h, patch_res_w)

        projected_features: List[torch.Tensor] = []
        register_vec = torch.zeros(image.shape[0], self.decoder_dim, device=image.device, dtype=image.dtype)

        for i, layer_idx in enumerate(self.layer_indices):
            if layer_idx >= len(hidden_states):
                raise IndexError(
                    f"Layer index {layer_idx} is out of range for backbone with {len(hidden_states)} hidden states."
                )
            layer_output = hidden_states[layer_idx]
            if self.num_register_tokens > 0 and layer_idx == self.layer_indices[-1]:
                start = 1
                end = min(start + self.num_register_tokens, layer_output.shape[1])
                register_tokens = layer_output[:, start:end, :]
                register_vec = self.register_proj(register_tokens.mean(dim=1))
            patch_tokens = layer_output[:, self.num_special_tokens :, :]
            feature_map = self._reassemble_tokens(patch_tokens, patch_res)
            projected_features.append(self.projection_layers[i](feature_map))
        return projected_features, register_vec

    def _get_dinov2_intermediates(self, image: torch.Tensor):
        if not hasattr(self.backbone, "get_intermediate_layers"):
            raise RuntimeError("DINOv2 backbone does not expose get_intermediate_layers.")
        calls = [
            dict(n=self.layer_indices, reshape=False, return_class_token=True, norm=False),
            dict(n=self.layer_indices, reshape=False, return_class_token=True),
            dict(n=self.layer_indices, reshape=False),
            dict(n=self.layer_indices),
        ]
        for kwargs in calls:
            try:
                return self.backbone.get_intermediate_layers(image, **kwargs)
            except TypeError:
                continue
        raise RuntimeError("Unable to call DINOv2 get_intermediate_layers with supported arguments.")

    def _forward_dinov2(self, image: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        image = self._pad_to_patch_multiple(image, self.patch_size)
        features = self._get_dinov2_intermediates(image)
        patch_res_h = max(1, image.shape[2] // self.patch_size)
        patch_res_w = max(1, image.shape[3] // self.patch_size)
        patch_res = (patch_res_h, patch_res_w)

        projected_features: List[torch.Tensor] = []
        cls_token_last = None
        for i, feat in enumerate(features):
            patch_tokens = feat
            cls_token = None
            if isinstance(feat, (tuple, list)):
                patch_tokens = feat[0]
                if len(feat) > 1:
                    cls_token = feat[1]
            if patch_tokens.dim() == 4:
                feature_map = patch_tokens
            else:
                if patch_tokens.shape[1] == patch_res_h * patch_res_w + self.num_special_tokens:
                    patch_tokens = patch_tokens[:, self.num_special_tokens :, :]
                feature_map = self._reassemble_tokens(patch_tokens, patch_res)
            projected_features.append(self.projection_layers[i](feature_map))
            if cls_token is not None:
                cls_token_last = cls_token

        if cls_token_last is not None:
            if cls_token_last.dim() == 3:
                cls_token_last = cls_token_last[:, 0, :]
            register_vec = self.register_proj(cls_token_last)
        else:
            register_vec = torch.zeros(image.shape[0], self.decoder_dim, device=image.device, dtype=image.dtype)
        return projected_features, register_vec

    @staticmethod
    def _pad_to_patch_multiple(image: torch.Tensor, patch_size: int) -> torch.Tensor:
        height, width = image.shape[-2:]
        pad_h = (patch_size - (height % patch_size)) % patch_size
        pad_w = (patch_size - (width % patch_size)) % patch_size
        if pad_h == 0 and pad_w == 0:
            return image
        # Replicate border pixels to avoid introducing zero-valued frame artifacts.
        return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")

    def _forward_convnext(self, image: torch.Tensor) -> List[torch.Tensor]:
        captured: Dict[int, torch.Tensor] = {}
        x = image
        for idx, layer in enumerate(self.backbone.features):
            x = layer(x)
            if idx in self.layer_indices:
                captured[idx] = x
        missing = [idx for idx in self.layer_indices if idx not in captured]
        if missing:
            raise RuntimeError(f"Missing ConvNeXt feature maps for indices {missing}.")
        return [captured[idx] for idx in self.layer_indices]

    def forward(self, image: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor | None]:
        if self.freeze_backbone:
            self.backbone.eval()
        grad_ctx = torch.enable_grad if self.enable_backbone_grad else torch.no_grad
        with grad_ctx():
            if self.backbone_type == "dinov3":
                projected_features, register_vec = self._forward_dinov3(image)
                pyramid = self._build_feature_pyramid(projected_features)
                pyramid = self._align_pyramid_to_image(pyramid, image.shape[-2:])
                return pyramid, register_vec

            if self.backbone_type == "dinov2":
                projected_features, register_vec = self._forward_dinov2(image)
                pyramid = self._build_feature_pyramid(projected_features)
                pyramid = self._align_pyramid_to_image(pyramid, image.shape[-2:])
                return pyramid, register_vec

            raw_features = self._forward_convnext(image)
            projected = [self.fusion_layers[i](self.projection_layers[i](feat)) for i, feat in enumerate(raw_features)]
            if len(projected) >= 4:
                pyramid = {"p2": projected[0], "p3": projected[1], "p4": projected[2], "p5": projected[3]}
            else:
                pyramid = self._build_feature_pyramid(projected)
            pyramid = self._align_pyramid_to_image(pyramid, image.shape[-2:])
            return pyramid, None


# Backwards compatibility alias
HFA_Adapter_V2 = HFA_Adapter_V3
