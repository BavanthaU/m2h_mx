"""Dataset builders for the M2H-MX release package."""
from __future__ import annotations

from typing import Dict, Tuple

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from m2h_mx.configs import DatasetConfig, TaskConfig, TrainingConfig
from .nyud import NYUDDataset
from .cityscapes import CityscapesDataset
from .scannet import ScanNetDataset


DATASET_REGISTRY = {
    "nyud": NYUDDataset,
    "nyudv2": NYUDDataset,
    "cityscapes": CityscapesDataset,
    "scannet": ScanNetDataset,
}


def build_dataset(cfg: DatasetConfig, task_cfg: TaskConfig, *, split: str = "train"):
    key = cfg.name.lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Dataset '{cfg.name}' is not registered.")
    dataset_cls = DATASET_REGISTRY[key]
    return dataset_cls(cfg, task_cfg, split=split)


def build_dataloader(
    cfg: DatasetConfig,
    train_cfg: TrainingConfig,
    task_cfg: TaskConfig,
    *,
    shuffle: bool = True,
    split: str = "train",
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[object, DataLoader, DistributedSampler | None]:
    dataset = build_dataset(cfg, task_cfg, split=split)
    sampler = None
    if distributed:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        shuffle = False
    batch_size = train_cfg.batch_size
    if split != "train" and getattr(train_cfg, "eval_batch_size", None):
        batch_size = train_cfg.eval_batch_size
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=train_cfg.num_workers,
        pin_memory=train_cfg.device.startswith("cuda"),
        drop_last=shuffle,
    )
    return dataset, loader, sampler


__all__ = ["build_dataset", "build_dataloader", "DATASET_REGISTRY"]
