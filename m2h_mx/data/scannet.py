"""ScanNet 25k dataset loader for semantic segmentation + depth."""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

from m2h_mx.configs import DatasetConfig, TaskConfig


class ScanNetDataset(Dataset):
    """
    Lightweight loader for the ScanNet 25k frames release.
    Expects the directory structure produced by the official download script:
    root/
      scannetv2_train.txt
      scannetv2_val.txt
      tasks/scannet_frames_25k/sceneXXXX_YY/{color,depth,label,instance,pose, intrinsics_*.txt}
    """

    # Raw NYU40 ids kept by ScanNet; evaluated on 20 semantic classes.
    VALID_CLASS_IDS = (
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 14, 16, 24, 28, 33, 34, 36, 39,
    )

    def __init__(self, cfg: DatasetConfig, task_cfg: TaskConfig, *, split: str = "train"):
        if task_cfg.include_edge or task_cfg.include_normals or task_cfg.include_plane:
            raise ValueError("ScanNet loader supports only semseg+depth tasks.")

        self.cfg = cfg
        self.task_cfg = task_cfg
        self.root = Path(cfg.root)
        self.frames_root = self.root / "tasks" / "scannet_frames_25k"
        self.split = split.lower()
        split_file = self.root / f"scannetv2_{self.split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file '{split_file}' not found.")

        with split_file.open("r", encoding="utf-8") as handle:
            scene_ids = [line.strip() for line in handle if line.strip()]
        if not scene_ids:
            raise RuntimeError(f"No scene ids found in split file '{split_file}'.")
        self.scene_ids = scene_ids

        stats = cfg.normalization
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).view(3, 1, 1)
        self.image_size: Tuple[int, int] = tuple(cfg.image_size)  # (H, W)
        self.min_depth = float(cfg.min_depth) if cfg.min_depth is not None else 0.0
        self.max_depth = float(cfg.max_depth) if cfg.max_depth is not None else float("inf")
        self.ignore_index = float(getattr(cfg, "ignore_index", 255))

        # Label remap: raw id -> train id, ignore everything else.
        self.label_map = np.full(256, cfg.ignore_index, dtype=np.int64)
        for idx, cid in enumerate(self.VALID_CLASS_IDS):
            self.label_map[cid] = idx

        # Cache per-scene intrinsics and frame sizes.
        self.scene_intrinsics: Dict[str, Dict[str, float]] = {}
        self.scene_sizes: Dict[str, Tuple[int, int]] = {}

        self.samples: List[Dict[str, object]] = []
        for scene_id in self.scene_ids:
            scene_dir = self.frames_root / scene_id
            if not scene_dir.exists():
                raise FileNotFoundError(f"Scene directory '{scene_dir}' missing.")
            color_dir = scene_dir / "color"
            depth_dir = scene_dir / "depth"
            label_dir = scene_dir / "label"
            pose_dir = scene_dir / "pose"
            if not color_dir.exists() or not depth_dir.exists() or not label_dir.exists():
                raise FileNotFoundError(f"Incomplete scene data under '{scene_dir}'.")

            intr_path = scene_dir / "intrinsics_color.txt"
            self.scene_intrinsics[scene_id] = self._read_intrinsics(intr_path)

            color_paths = sorted(color_dir.glob("*.jpg"))
            if not color_paths:
                continue
            with Image.open(color_paths[0]) as img:
                self.scene_sizes[scene_id] = img.size  # (W, H)

            for img_path in color_paths:
                frame = img_path.stem
                depth_path = depth_dir / f"{frame}.png"
                label_path = label_dir / f"{frame}.png"
                pose_path = pose_dir / f"{frame}.txt" if pose_dir.exists() else None
                if not depth_path.exists() or not label_path.exists():
                    continue
                self.samples.append(
                    {
                        "scene": scene_id,
                        "frame": frame,
                        "color": img_path,
                        "depth": depth_path,
                        "label": label_path,
                        "pose": pose_path,
                    }
                )

        if not self.samples:
            raise RuntimeError(f"No samples found for split '{split}' under {self.frames_root}.")

        # Augmentation knobs follow NYUD semantics for consistency.
        aug_cfg = getattr(cfg, "augment", {}) or {}
        if self.split != "train":
            aug_cfg = {}
        self.aug_flip = bool(aug_cfg.get("horizontal_flip", False))
        self.aug_color_jitter = aug_cfg.get("color_jitter", {})
        self.aug_erase_prob = float(aug_cfg.get("erase_prob", 0.0))
        self.aug_random_scale = aug_cfg.get("random_scale")
        self.aug_random_crop = bool(aug_cfg.get("random_crop", False))

    def __len__(self) -> int:
        return len(self.samples)

    def _mask_invalid_depth(self, depth: torch.Tensor) -> torch.Tensor:
        mask = (~torch.isfinite(depth)) | (depth <= 0) | (depth < self.min_depth) | (depth > self.max_depth)
        if mask.any():
            depth = depth.clone()
            # Keep invalids as zero to mirror ScanNet annotations while masking them out in losses/metrics.
            depth[mask] = 0.0
        return depth

    @staticmethod
    def _read_intrinsics(path: Path) -> Dict[str, float]:
        if not path.exists():
            raise FileNotFoundError(f"Intrinsics file '{path}' not found.")
        with path.open("r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        if len(lines) < 2:
            raise RuntimeError(f"Invalid intrinsics file at {path}")
        row1 = [float(x) for x in lines[0].split()]
        row2 = [float(x) for x in lines[1].split()]
        return {"fx": row1[0], "fy": row2[1], "cx": row1[2], "cy": row2[2]}

    @staticmethod
    def _scale_intrinsics(K: Dict[str, float], W0: int, H0: int, W1: int, H1: int) -> Dict[str, float]:
        """Scale intrinsics from (W0,H0) -> (W1,H1)."""
        sx, sy = float(W1) / float(W0), float(H1) / float(H0)
        return {
            "fx": float(K["fx"]) * sx,
            "fy": float(K["fy"]) * sy,
            "cx": float(K["cx"]) * sx,
            "cy": float(K["cy"]) * sy,
        }

    def _effective_intrinsics(self, scene: str) -> torch.Tensor:
        W0, H0 = self.scene_sizes[scene]
        Ht, Wt = self.image_size
        scaled = self._scale_intrinsics(self.scene_intrinsics[scene], W0, H0, Wt, Ht)
        return torch.tensor([scaled["fx"], scaled["fy"], scaled["cx"], scaled["cy"]], dtype=torch.float32)

    def _load_image(self, path: Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        if image.size != self.image_size[::-1]:
            image = image.resize(self.image_size[::-1], Image.BILINEAR)
        image_np = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        return (tensor - self.mean) / self.std

    def _load_depth(self, path: Path) -> torch.Tensor:
        depth = np.array(Image.open(path)).astype(np.float32)
        depth = depth / 1000.0  # Convert millimeters -> meters.
        # Resize using nearest to avoid mixing invalid values.
        if depth.shape != self.image_size:
            depth_img = Image.fromarray(depth)
            depth_img = depth_img.resize(self.image_size[::-1], Image.NEAREST)
            depth = np.array(depth_img).astype(np.float32)
        depth_t = torch.from_numpy(depth).unsqueeze(0)
        return self._mask_invalid_depth(depth_t)

    def _load_semseg(self, path: Path) -> torch.Tensor:
        label = Image.open(path)
        if label.size != self.image_size[::-1]:
            label = label.resize(self.image_size[::-1], Image.NEAREST)
        raw = np.array(label).astype(np.uint8)
        mapped = self.label_map[raw]
        return torch.from_numpy(mapped).long().unsqueeze(0)

    def __getitem__(self, idx: int):
        record = self.samples[idx]
        image = self._load_image(record["color"])
        sample = {
            "image": image,
            "intrinsics": self._effective_intrinsics(record["scene"]),
            "meta": {
                "img_name": f"{record['scene']}_{record['frame']}",
                "scene": record["scene"],
                "frame": record["frame"],
                "img_size": self.image_size,
            },
        }
        if self.task_cfg.include_depth:
            sample["depth"] = self._load_depth(record["depth"])
        if self.task_cfg.include_semseg:
            sample["semseg"] = self._load_semseg(record["label"])
        sample = self._apply_augmentations(sample)
        return sample

    # --- Augmentations (mirrors NYUDDataset for consistency) ---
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
        if self.aug_erase_prob > 0 and random.random() < self.aug_erase_prob:
            sample["image"] = self._random_erase(sample["image"])
        return sample

    def _resize_sample(self, sample: dict, size: Tuple[int, int]) -> dict:
        target_h, target_w = size
        old_h, old_w = sample["meta"]["img_size"]
        for key, mode in (("image", "bilinear"), ("depth", "bilinear"), ("semseg", "nearest")):
            if key in sample and sample[key] is not None:
                sample[key] = self._resize_tensor(sample[key], size, mode)
        if "depth" in sample and sample["depth"] is not None:
            sample["depth"] = self._mask_invalid_depth(sample["depth"])
        if "intrinsics" in sample:
            scale_h = target_h / old_h
            scale_w = target_w / old_w
            scale_vec = torch.tensor([scale_w, scale_h, scale_w, scale_h], dtype=sample["intrinsics"].dtype)
            sample["intrinsics"] = sample["intrinsics"] * scale_vec
            sample["meta"]["img_size"] = (target_h, target_w)
        return sample

    def _random_crop_sample(self, sample: dict, size: Tuple[int, int]) -> dict:
        target_h, target_w = size
        H, W = sample["meta"]["img_size"]
        pad_h = max(0, target_h - H)
        pad_w = max(0, target_w - W)
        if pad_h > 0 or pad_w > 0:
            pad = (0, pad_w, 0, pad_h)
            for key in ("image", "depth", "semseg"):
                if key in sample and sample[key] is not None:
                    dtype = sample[key].dtype
                    sample[key] = F.pad(sample[key].unsqueeze(0).float(), pad, mode="reflect").squeeze(0)
                    if dtype.is_floating_point is False:
                        sample[key] = sample[key].to(dtype)
            H += pad_h
            W += pad_w
        top = random.randint(0, max(0, H - target_h))
        left = random.randint(0, max(0, W - target_w))
        for key in ("image", "depth", "semseg"):
            tensor = sample.get(key)
            if tensor is not None:
                sample[key] = tensor[..., top:top + target_h, left:left + target_w]
        if "intrinsics" in sample:
            intr = sample["intrinsics"].clone()
            intr[2] -= left
            intr[3] -= top
            sample["intrinsics"] = intr
        sample["meta"]["img_size"] = (target_h, target_w)
        return sample

    def _horizontal_flip(self, sample: dict) -> dict:
        for key in ("image", "depth", "semseg"):
            tensor = sample.get(key)
            if tensor is not None:
                sample[key] = torch.flip(tensor, dims=[-1])
        if "intrinsics" in sample:
            intr = sample["intrinsics"].clone()
            width = sample["meta"]["img_size"][1]
            intr[2] = (width - 1) - intr[2]
            sample["intrinsics"] = intr
        return sample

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

    def _resize_tensor(self, tensor: torch.Tensor, size: Tuple[int, int], mode: str) -> torch.Tensor:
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


__all__ = ["ScanNetDataset"]
