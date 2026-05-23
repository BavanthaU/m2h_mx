"""Cityscapes dataset loader matching MTMamba."""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset
from PIL import Image

from m2h_mx.configs import DatasetConfig, TaskConfig


def _list_images(root: Path, split: str) -> List[Path]:
    base = root / "leftImg8bit" / split
    if not base.exists():
        raise FileNotFoundError(f"Cityscapes images directory '{base}' not found.")
    return sorted(base.rglob("*.png"))


class CityscapesDataset(Dataset):
    def __init__(self, cfg: DatasetConfig, task_cfg: TaskConfig, *, split: str = "train"):
        if task_cfg.include_edge or task_cfg.include_normals:
            raise ValueError("Cityscapes loader supports only semseg/depth tasks.")
        self.cfg = cfg
        self.task_cfg = task_cfg
        self.root = Path(cfg.root)
        # Default to CreStereo disparity unless overridden in config.
        self.disparity_subdir = cfg.disparity_subdir or "crestereo_disparity"
        self.crop_bottom = int(cfg.crop_bottom) if cfg.crop_bottom is not None else 0
        self.split = split
        self.image_paths = _list_images(self.root, split)
        if not self.image_paths:
            raise RuntimeError(f"No images found for split '{split}' in {self.root}.")
        self.label_base = self.root / "gtFine" / split
        self.depth_base = self.root / self.disparity_subdir / split
        self.image_size = tuple(cfg.image_size)

        self.void_classes = [0, 1, 2, 3, 4, 5, 6, 9, 10, 14, 15, 16, 18, 29, 30, -1]
        self.valid_classes = [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]
        self.class_map = dict(zip(self.valid_classes, range(19)))

        stats = cfg.normalization
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _resolve_label_path(self, image_path: Path) -> Path:
        rel = image_path.relative_to(self.root / "leftImg8bit" / self.split)
        label_name = rel.name.replace("leftImg8bit", "gtFine_labelIds")
        return self.label_base / rel.parent / label_name

    def _resolve_depth_path(self, image_path: Path) -> Path:
        rel = image_path.relative_to(self.root / "leftImg8bit" / self.split)
        depth_name = rel.name.replace("leftImg8bit", self.disparity_subdir)

        def _select_path(base: Path, name: str) -> Path | None:
            npy_path = base / rel.parent / name.replace(".png", ".npy")
            if npy_path.exists():
                return npy_path
            png_path = base / rel.parent / name
            if png_path.exists():
                return png_path
            return None

        path = _select_path(self.depth_base, depth_name)
        if path is not None:
            return path
        # Fallback to original Cityscapes disparity naming if CreStereo is missing.
        if self.disparity_subdir != "disparity":
            fallback_base = self.root / "disparity" / self.split
            fallback_name = rel.name.replace("leftImg8bit", "disparity")
            path = _select_path(fallback_base, fallback_name)
            if path is not None:
                return path
        return self.depth_base / rel.parent / depth_name

    def _load_image(self, image_path: Path) -> torch.Tensor:
        image = Image.open(image_path).convert("RGB")
        if self.crop_bottom > 0:
            w, h = image.size
            image = image.crop((0, 0, w, max(1, h - self.crop_bottom)))
        if image.size != self.image_size[::-1]:
            image = image.resize(self.image_size[::-1], Image.BILINEAR)
        image_np = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        tensor = (tensor - self.mean) / self.std
        return tensor

    def _load_semseg(self, label_path: Path) -> torch.Tensor:
        label = Image.open(label_path)
        if self.crop_bottom > 0:
            w, h = label.size
            label = label.crop((0, 0, w, max(1, h - self.crop_bottom)))
        if label.size != self.image_size[::-1]:
            label = label.resize(self.image_size[::-1], Image.NEAREST)
        label_np = np.array(label).astype(np.int64)
        for void in self.void_classes:
            label_np[label_np == void] = self.cfg.ignore_index
        temp = label_np.copy()
        for valid in self.valid_classes:
            label_np[temp == valid] = self.class_map[valid]
        label_np[temp == self.cfg.ignore_index] = self.cfg.ignore_index
        return torch.from_numpy(label_np).long().unsqueeze(0)

    def _load_depth(self, depth_path: Path) -> torch.Tensor:
        if depth_path.suffix == ".npy":
            depth = np.load(depth_path).astype(np.float32)
            if depth.ndim == 3:
                if depth.shape[0] == 1:
                    depth = depth[0]
                elif depth.shape[-1] == 1:
                    depth = depth[..., 0]
            invalid = ~np.isfinite(depth)
            depth[invalid] = -1
            depth[depth <= 0] = -1
        else:
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            depth[depth > 0] = (depth[depth > 0] - 1) / 256.0
            depth[depth == 0] = -1
        if self.crop_bottom > 0 and depth.ndim >= 2:
            depth = depth[: max(1, depth.shape[0] - self.crop_bottom), :]
        if depth.shape[:2] != self.image_size:
            depth = cv2.resize(depth, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST)
        depth_tensor = torch.from_numpy(depth).unsqueeze(0)
        return depth_tensor

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        sample = {
            "image": self._load_image(image_path),
            "meta": {
                "img_name": image_path.stem,
                "img_size": self.image_size,
            },
        }
        if self.task_cfg.include_semseg:
            label_path = self._resolve_label_path(image_path)
            sample["semseg"] = self._load_semseg(label_path)
        if self.task_cfg.include_depth:
            depth_path = self._resolve_depth_path(image_path)
            sample["depth"] = self._load_depth(depth_path)
        return sample


__all__ = ["CityscapesDataset"]
