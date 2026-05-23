"""NYUD dataset loader mirroring the MTMamba implementation."""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from pathlib import Path
import random

from m2h_mx.configs import DatasetConfig, TaskConfig
from m2h_mx.models.utils.geometry import warp_depth, warp_image


class NYUDDataset(Dataset):
    """NYUD multi-task dataset as used by MTMamba/ASTMT."""

    # Canonical Kinect v1 intrinsics at 640x480 (RGB-D aligned)
    _NYU_BASE_K = dict(fx=525.0, fy=525.0, cx=319.5, cy=239.5, W=640, H=480)

    def __init__(self, cfg: DatasetConfig, task_cfg: TaskConfig, *, split: str = "train"):
        self.cfg = cfg
        self.task_cfg = task_cfg
        self.root = Path(cfg.root)
        self.image_dir = self.root / "images"
        self.edge_dir = self.root / "edge"
        self.include_plane = getattr(task_cfg, "include_plane", False)
        plane_gt_subdir = getattr(cfg, "plane_gt_subdir", None)
        if self.include_plane:
            if not plane_gt_subdir:
                raise RuntimeError("plane_gt_subdir must be set for plane supervision.")
            self.prtr_dir = self.root / plane_gt_subdir
        else:
            self.prtr_dir = None
        self.semseg_dir = self.root / "segmentation"
        self.normals_dir = self.root / "normals"
        self.depth_dir = self.root / "depth"
        self.splits_dir = self.root / "gt_sets"
        split_file = self.splits_dir / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file '{split_file}' not found.")
        with split_file.open("r", encoding="utf-8") as handle:
            self.im_ids = [line.strip() for line in handle if line.strip()]
        if not self.im_ids:
            raise RuntimeError(f"No entries found in split file '{split_file}'.")

        self.image_size = tuple(cfg.image_size)  # (H, W)
        stats = cfg.normalization
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).view(3, 1, 1)

        self.include_edge = task_cfg.include_edge
        self.include_semseg = task_cfg.include_semseg
        self.include_normals = task_cfg.include_normals
        self.include_depth = task_cfg.include_depth
        self.metric_aware = getattr(cfg, "metric_aware", False)
        canon_intr = cfg.canonical_intrinsics if cfg.canonical_intrinsics else cfg.intrinsics
        self.canonical_intrinsics = torch.tensor(
            [canon_intr["fx"], canon_intr["fy"], canon_intr["cx"], canon_intr["cy"]],
            dtype=torch.float32,
        )
        if split.lower() == "train":
            aug_cfg = getattr(cfg, "augment", {}) or {}
        else:
            aug_cfg = {}
        self.aug_flip = bool(aug_cfg.get("horizontal_flip", False))
        self.aug_color_jitter = aug_cfg.get("color_jitter", {})
        self.aug_erase_prob = float(aug_cfg.get("erase_prob", 0.0))
        self.aug_random_scale = aug_cfg.get("random_scale")
        self.aug_random_crop = bool(aug_cfg.get("random_crop", False))
        self.aug_pose_deg = 0.0  # pose jitter disabled
        # Advanced augmentations (train split only)
        self.aug_blur_prob = float(aug_cfg.get("blur_prob", 0.0))
        self.aug_noise_std = float(aug_cfg.get("noise_std", 0.0))
        gamma_cfg = aug_cfg.get("gamma")
        self.aug_gamma = tuple(gamma_cfg) if gamma_cfg else None

    def __len__(self) -> int:
        return len(self.im_ids)

    @staticmethod
    def _scale_intrinsics(K: dict, W0: int, H0: int, W1: int, H1: int, crop_xy: tuple[int, int] | None = None) -> dict:
        """Scale pinhole intrinsics from size (W0,H0) to (W1,H1), optionally shift by crop origin."""
        fx, fy, cx, cy = float(K["fx"]), float(K["fy"]), float(K["cx"]), float(K["cy"])
        sx, sy = float(W1) / float(W0), float(H1) / float(H0)
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        if crop_xy is not None:
            x0, y0 = crop_xy
            cx, cy = cx - float(x0), cy - float(y0)
        return dict(fx=fx, fy=fy, cx=cx, cy=cy)

    def _effective_intrinsics(self, name: str) -> torch.Tensor:
        """
        Compute intrinsics for this sample after resizing to self.image_size.
        Base: Kinect v1 at 640x480 -> scale to original file size -> scale to final size.
        """
        # Read original RGB size without resizing
        img_path = self.image_dir / f"{name}.png"
        with Image.open(img_path) as im:
            W_orig, H_orig = im.size  # PIL gives (W, H)

        H_tgt, W_tgt = self.image_size  # stored as (H, W)

        # 1) Base intrinsics at 640x480 -> original file size
        K0 = self._NYU_BASE_K
        K_orig = self._scale_intrinsics(K0, K0["W"], K0["H"], W_orig, H_orig)

        # 2) Original size -> final network size used by this loader
        K_eff = self._scale_intrinsics(K_orig, W_orig, H_orig, W_tgt, H_tgt)

        return torch.tensor([K_eff["fx"], K_eff["fy"], K_eff["cx"], K_eff["cy"]], dtype=torch.float32)

    @staticmethod
    def _vector_to_matrix(vec: torch.Tensor) -> torch.Tensor:
        if vec.dim() == 1:
            vec = vec.unsqueeze(0)
        fx, fy, cx, cy = vec.unbind(dim=-1)
        ones = torch.ones_like(fx)
        zeros = torch.zeros_like(fx)
        row1 = torch.stack((fx, zeros, cx), dim=-1)
        row2 = torch.stack((zeros, fy, cy), dim=-1)
        row3 = torch.stack((zeros, zeros, ones), dim=-1)
        return torch.stack((row1, row2, row3), dim=-2)

    def _load_image(self, name: str) -> torch.Tensor:
        image = Image.open(self.image_dir / f"{name}.png").convert("RGB")
        if image.size != self.image_size[::-1]:
            image = image.resize(self.image_size[::-1], Image.BILINEAR)
        image_np = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        tensor = (tensor - self.mean) / self.std
        return tensor

    def _load_edge(self, name: str) -> torch.Tensor:
        edge = Image.open(self.edge_dir / f"{name}.png").convert("L")
        if edge.size != self.image_size[::-1]:
            edge = edge.resize(self.image_size[::-1], Image.NEAREST)
        edge_np = np.array(edge).astype(np.float32) / 255.0
        return torch.from_numpy(edge_np).unsqueeze(0)

    def _load_plane_mask(self, name: str) -> torch.Tensor:
        # PlaneRecTR style: npz with plane_instance
        npz_path = self.prtr_dir / f"plane_instance_{int(name):d}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Plane npz not found for {name} at {npz_path}")
        data = np.load(npz_path)
        mask_np = data["plane_instance"].astype(np.int64)
        mask_img = Image.fromarray(mask_np.astype(np.uint16))
        if mask_img.size != self.image_size[::-1]:
            mask_img = mask_img.resize(self.image_size[::-1], Image.NEAREST)
        mask_np = np.array(mask_img).astype(np.int64)
        return torch.from_numpy(mask_np).unsqueeze(0)

    def _load_plane_params(self, name: str) -> torch.Tensor | None:
        npz_path = self.prtr_dir / f"plane_instance_{int(name):d}.npz"
        if not npz_path.exists():
            return None
        data = np.load(npz_path)
        params_np = data["plane_param"].astype(np.float32)  # shape [N,3] (normal + offset)
        # Broadcast per-plane params to per-pixel map using plane_instance
        instance_map = data["plane_instance"].astype(np.int64)
        H, W = instance_map.shape
        params_map = np.zeros((H, W, 3), dtype=np.float32)
        for idx, param in enumerate(params_np, start=1):
            params_map[instance_map == idx] = param
        params_tensor = torch.from_numpy(params_map).permute(2, 0, 1).unsqueeze(0)
        if params_tensor.shape[-2:] != self.image_size:
            params_tensor = F.interpolate(
                params_tensor, size=self.image_size, mode="bilinear", align_corners=False
            )
        return params_tensor.squeeze(0)

    def _load_semseg(self, name: str) -> torch.Tensor:
        semseg = Image.open(self.semseg_dir / f"{name}.png")
        if semseg.size != self.image_size[::-1]:
            semseg = semseg.resize(self.image_size[::-1], Image.NEAREST)
        tensor = torch.from_numpy(np.array(semseg).astype(np.int64)).long()
        tensor = tensor - 1
        tensor[tensor == -1] = self.cfg.ignore_index
        return tensor.unsqueeze(0)

    def _load_normals(self, name: str) -> torch.Tensor:
        normals = Image.open(self.normals_dir / f"{name}.png").convert("RGB")
        if normals.size != self.image_size[::-1]:
            normals = normals.resize(self.image_size[::-1], Image.BICUBIC)
        normals_np = np.array(normals).astype(np.float32)
        normals_np = 2 * (normals_np / 255.0) - 1.0
        return torch.from_numpy(normals_np).permute(2, 0, 1)

    def _load_depth(self, name: str) -> torch.Tensor:
        npy_path = self.depth_dir / f"{name}.npy"
        if npy_path.exists():
            depth_np = np.load(npy_path).astype(np.float32)
        else:
            depth_img = Image.open(self.depth_dir / f"{name}.png")
            depth_np = np.array(depth_img).astype(np.float32)
        if depth_np.shape != self.image_size:
            depth_img = Image.fromarray(depth_np)
            depth_img = depth_img.resize(self.image_size[::-1], Image.NEAREST)
            depth_np = np.array(depth_img).astype(np.float32)
        depth_tensor = torch.from_numpy(depth_np).unsqueeze(0)
        if self.cfg.min_depth is not None or self.cfg.max_depth is not None:
            min_d = self.cfg.min_depth if self.cfg.min_depth is not None else float("-inf")
            max_d = self.cfg.max_depth if self.cfg.max_depth is not None else float("inf")
            depth_tensor = depth_tensor.clamp_(min=min_d, max=max_d)
        return depth_tensor

    def __getitem__(self, idx: int):
        name = self.im_ids[idx]
        image_tensor = self._load_image(name)
        edge_tensor = self._load_edge(name) if self.include_edge else None
        plane_mask_tensor = self._load_plane_mask(name) if self.include_plane else None
        plane_params_tensor = self._load_plane_params(name) if self.include_plane else None
        semseg_tensor = self._load_semseg(name) if self.include_semseg else None
        normals_tensor = self._load_normals(name) if self.include_normals else None
        depth_tensor = self._load_depth(name) if self.include_depth else None

        sample = {
            "image": image_tensor,
            "meta": {
                "img_name": name,
                "img_size": self.image_size,  # (H, W)
            },
            "intrinsics": self._effective_intrinsics(name),  # tensor [4] -> collates to [N,4]
        }
        if self.metric_aware:
            original_vec = sample["intrinsics"]
            original_K = self._vector_to_matrix(original_vec)
            canonical_K = self._vector_to_matrix(self.canonical_intrinsics)
            sample["image"] = warp_image(image_tensor.unsqueeze(0), original_K, canonical_K).squeeze(0)

            if depth_tensor is not None:
                sample["depth_metric"] = depth_tensor.clone()
                depth_tensor = warp_depth(depth_tensor.unsqueeze(0), original_K, canonical_K).squeeze(0)
                sample["depth_canonical"] = depth_tensor
            if edge_tensor is not None:
                edge_tensor = warp_depth(edge_tensor.unsqueeze(0), original_K, canonical_K).squeeze(0)
            if semseg_tensor is not None:
                warped_seg = warp_depth(
                    semseg_tensor.float().unsqueeze(0),
                    original_K,
                    canonical_K,
                    mode="nearest",
                ).squeeze(0)
                semseg_tensor = warped_seg.long()
            if normals_tensor is not None:
                normals_tensor = warp_image(normals_tensor.unsqueeze(0), original_K, canonical_K).squeeze(0)
            if plane_mask_tensor is not None:
                plane_mask_tensor = warp_depth(plane_mask_tensor.unsqueeze(0), original_K, canonical_K).squeeze(0)
            if plane_params_tensor is not None:
                plane_params_tensor = warp_image(plane_params_tensor.unsqueeze(0), original_K, canonical_K).squeeze(0)
            sample["K_original"] = original_K.squeeze(0)
            sample["K_canonical"] = canonical_K.squeeze(0)
            sample["canonical_intrinsics"] = self.canonical_intrinsics
        if self.include_edge and edge_tensor is not None:
            sample["edge"] = edge_tensor
        if self.include_plane and plane_mask_tensor is not None:
            sample["plane_mask"] = plane_mask_tensor
        if self.include_plane and plane_params_tensor is not None:
            sample["plane_params"] = plane_params_tensor
        if self.include_semseg and semseg_tensor is not None:
            sample["semseg"] = semseg_tensor
        if self.include_normals and normals_tensor is not None:
            sample["normals"] = normals_tensor
        if self.include_depth and depth_tensor is not None:
            sample["depth"] = depth_tensor
        sample = self._apply_augmentations(sample)
        return sample

    def _apply_augmentations(self, sample: dict) -> dict:
        image = sample.get("image")
        if image is None:
            return sample
        _, H, W = image.shape
        resized = False
        if self.aug_random_scale:
            scale = random.uniform(float(self.aug_random_scale[0]), float(self.aug_random_scale[1]))
            scaled_size = (max(16, int(H * scale)), max(16, int(W * scale)))
            sample = self._resize_sample(sample, scaled_size)
            resized = True
        if self.aug_random_crop:
            sample = self._random_crop_sample(sample, self.image_size)
        elif resized:
            sample = self._resize_sample(sample, self.image_size)
        if self.aug_flip and random.random() < 0.5:
            sample = self._horizontal_flip(sample)
        if self.aug_color_jitter:
            sample["image"] = self._color_jitter(sample["image"])
        if self.aug_gamma:
            g_min, g_max = self.aug_gamma
            gamma = random.uniform(float(g_min), float(g_max))
            sample["image"] = self._apply_gamma(sample["image"], gamma)
        if self.aug_blur_prob > 0 and random.random() < self.aug_blur_prob:
            sample["image"] = self._blur(sample["image"])
        if self.aug_noise_std > 0:
            sample["image"] = self._add_noise(sample["image"], self.aug_noise_std)
        if self.aug_erase_prob > 0 and random.random() < self.aug_erase_prob:
            sample["image"] = self._random_erase(sample["image"])
        return sample

    def _resize_sample(self, sample: dict, size: tuple[int, int]) -> dict:
        target_h, target_w = size
        old_h, old_w = sample["meta"]["img_size"]
        for key, mode in (("image", "bilinear"), ("depth", "bilinear"), ("depth_metric", "bilinear"), ("edge", "nearest"), ("semseg", "nearest"), ("plane_mask", "nearest")):
            if key in sample:
                sample[key] = self._resize_tensor(sample[key], size, mode)
        if "normals" in sample:
            sample["normals"] = self._resize_tensor(sample["normals"], size, "bilinear")
        if "plane_params" in sample:
            sample["plane_params"] = self._resize_tensor(sample["plane_params"], size, "bilinear")
        if "intrinsics" in sample:
            scale_h = target_h / old_h
            scale_w = target_w / old_w
            scale_vec = torch.tensor([scale_w, scale_h, scale_w, scale_h], dtype=sample["intrinsics"].dtype)
            sample["intrinsics"] = sample["intrinsics"] * scale_vec
            sample["meta"]["img_size"] = (target_h, target_w)
        return sample

    def _random_crop_sample(self, sample: dict, size: tuple[int, int]) -> dict:
        target_h, target_w = size
        H, W = sample["meta"]["img_size"]
        pad_h = max(0, target_h - H)
        pad_w = max(0, target_w - W)
        if pad_h > 0 or pad_w > 0:
            pad = (0, pad_w, 0, pad_h)
            for key in ("image", "depth", "depth_metric", "edge", "semseg", "normals", "plane_mask", "plane_params"):
                if key in sample and sample[key] is not None:
                    dtype = sample[key].dtype
                    sample[key] = F.pad(sample[key].unsqueeze(0).float(), pad, mode="reflect").squeeze(0)
                    if dtype.is_floating_point is False:
                        sample[key] = sample[key].to(dtype)
            H += pad_h
            W += pad_w
        top = random.randint(0, max(0, H - target_h))
        left = random.randint(0, max(0, W - target_w))
        for key in ("image", "depth", "depth_metric", "edge", "semseg", "normals", "plane_mask", "plane_params"):
            tensor = sample.get(key)
            if tensor is not None:
                sample[key] = tensor[..., top:top + target_h, left:left + target_w]
        if "intrinsics" in sample:
            sample["intrinsics"] = sample["intrinsics"].clone()
            sample["intrinsics"][2] -= left
            sample["intrinsics"][3] -= top
        sample["meta"]["img_size"] = (target_h, target_w)
        return sample

    def _horizontal_flip(self, sample: dict) -> dict:
        for key in ("image", "depth", "depth_metric", "edge", "semseg", "plane_mask", "plane_params"):
            tensor = sample.get(key)
            if tensor is not None:
                sample[key] = torch.flip(tensor, dims=[-1])
        normals = sample.get("normals")
        if normals is not None:
            normals = torch.flip(normals, dims=[-1])
            normals[:, 0, ...] = -normals[:, 0, ...]
            sample["normals"] = normals
        if "intrinsics" in sample:
            intr = sample["intrinsics"].clone()
            width = sample["meta"]["img_size"][1]
            intr[2] = (width - 1) - intr[2]
            sample["intrinsics"] = intr
        return sample

    def _warp_with_homography(self, tensor: torch.Tensor, H: torch.Tensor, mode: str) -> torch.Tensor:
        if tensor is None:
            return None
        C, Ht, Wt = tensor.shape
        device = tensor.device
        ys, xs = torch.meshgrid(
            torch.arange(Ht, device=device),
            torch.arange(Wt, device=device),
            indexing="ij",
        )
        ones = torch.ones_like(xs)
        coords = torch.stack([xs.reshape(-1), ys.reshape(-1), ones.reshape(-1)], dim=0).float()
        H_inv = torch.inverse(H)
        src = H_inv @ coords
        src = src / src[2:3]
        x = src[0].reshape(1, Ht, Wt)
        y = src[1].reshape(1, Ht, Wt)
        x_norm = (x / max(Wt - 1, 1)) * 2 - 1
        y_norm = (y / max(Ht - 1, 1)) * 2 - 1
        grid = torch.stack([x_norm, y_norm], dim=-1).to(device)
        # Explicit align_corners to suppress warnings and match PyTorch default behavior.
        align = False
        warped = F.grid_sample(
            tensor.unsqueeze(0).float(),
            grid,
            mode="nearest" if mode == "nearest" else "bilinear",
            padding_mode="border",
            align_corners=align,
        ).squeeze(0)
        if not tensor.dtype.is_floating_point:
            warped = warped.round().to(tensor.dtype)
        else:
            warped = warped.to(tensor.dtype)
        return warped

    def _color_jitter(self, image: torch.Tensor) -> torch.Tensor:
        mean = self.mean
        std = self.std
        denorm = image * std + mean
        params = self.aug_color_jitter
        if params.get("brightness"):
            factor = 1 + random.uniform(-params["brightness"], params["brightness"])
            denorm = denorm * factor
        if params.get("contrast"):
            factor = 1 + random.uniform(-params["contrast"], params["contrast"])
            mean_val = denorm.mean(dim=(1, 2), keepdim=True)
            denorm = (denorm - mean_val) * factor + mean_val
        if params.get("saturation"):
            factor = 1 + random.uniform(-params["saturation"], params["saturation"])
            gray = denorm.mean(dim=0, keepdim=True)
            denorm = torch.clamp(gray + (denorm - gray) * factor, 0.0, 1.0)
        if params.get("hue"):
            shift = random.uniform(-params["hue"], params["hue"])
            angle = shift * np.pi
            u = math.cos(angle)
            w = math.sin(angle)
            transform = torch.tensor(
                [
                    [0.299 + 0.701 * u + 0.168 * w,
                     0.587 - 0.587 * u + 0.330 * w,
                     0.114 - 0.114 * u - 0.497 * w],
                    [0.299 - 0.299 * u - 0.328 * w,
                     0.587 + 0.413 * u + 0.035 * w,
                     0.114 - 0.114 * u + 0.292 * w],
                    [0.299 - 0.300 * u + 1.250 * w,
                     0.587 - 0.588 * u - 1.050 * w,
                     0.114 + 0.886 * u - 0.203 * w],
                ],
                device=denorm.device,
                dtype=denorm.dtype,
            )
            flat = denorm.view(3, -1)
            denorm = torch.clamp((transform @ flat).view_as(denorm), 0.0, 1.0)
        denorm = torch.clamp(denorm, 0.0, 1.0)
        return (denorm - mean) / std

    def _random_erase(self, image: torch.Tensor) -> torch.Tensor:
        _, H, W = image.shape
        erase_h = max(8, int(H * 0.1))
        erase_w = max(8, int(W * 0.1))
        top = random.randint(0, max(0, H - erase_h))
        left = random.randint(0, max(0, W - erase_w))
        image[:, top:top + erase_h, left:left + erase_w] = 0.0
        return image

    def _add_noise(self, image: torch.Tensor, std: float) -> torch.Tensor:
        noise = torch.randn_like(image) * std
        noisy = image + noise
        return noisy

    def _apply_gamma(self, image: torch.Tensor, gamma: float) -> torch.Tensor:
        # Apply gamma in image space then re-normalize.
        denorm = image * self.std + self.mean
        denorm = denorm.clamp(0.0, 1.0) ** gamma
        return (denorm - self.mean) / self.std

    def _blur(self, image: torch.Tensor) -> torch.Tensor:
        # Lightweight 3x3 average blur.
        img = image.unsqueeze(0)
        blurred = F.avg_pool2d(img, kernel_size=3, stride=1, padding=1)
        return blurred.squeeze(0)

    def _resize_tensor(self, tensor: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
        if tensor is None:
            return None
        align = None
        if mode in {"bilinear", "bicubic"}:
            align = False
        resized = F.interpolate(tensor.unsqueeze(0).float(), size=size, mode=mode, align_corners=align).squeeze(0)
        if not tensor.dtype.is_floating_point:
            resized = resized.round().to(tensor.dtype)
        else:
            resized = resized.to(tensor.dtype)
        return resized

    @staticmethod
    def _rotate_normals(normals: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """Rotate a per-pixel normal map using a 3x3 rotation matrix."""
        if normals is None:
            return None
        C = normals.shape[0]
        if C != 3:
            return normals
        h, w = normals.shape[1:]
        rot = rotation.to(device=normals.device, dtype=normals.dtype)
        flat = normals.view(3, -1)
        rotated = rot @ flat
        return rotated.view(3, h, w)


__all__ = ["NYUDDataset"]
