"""Experiment configuration helpers for the public M2H-MX release."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional

import yaml


def _as_tuple(value: Iterable[int] | int) -> tuple[int, int]:
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        values = tuple(int(v) for v in value)
        if len(values) != 2:
            raise ValueError("image_size must contain two integers.")
        return values
    return (int(value), int(value))


@dataclass
class DatasetConfig:
    name: str = "NYUD"
    root: str = "data/NYUDv2"
    image_size: tuple[int, int] = (480, 640)
    num_classes: int = 40
    ignore_index: int = 255
    disparity_subdir: str | None = None
    crop_bottom: int | None = None
    min_depth: float | None = 0.001
    max_depth: float | None = 10.0
    visual_min_depth: float | None = None
    visual_max_depth: float | None = None
    normalization: Dict[str, Any] = field(
        default_factory=lambda: {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    )
    intrinsics: Dict[str, float] = field(
        default_factory=lambda: {"fx": 575.0, "fy": 575.0, "cx": 319.5, "cy": 239.5}
    )
    canonical_intrinsics: Dict[str, float] = field(
        default_factory=lambda: {"fx": 575.0, "fy": 575.0, "cx": 319.5, "cy": 239.5}
    )
    metric_aware: bool = False
    plane_gt_subdir: str | None = None
    augment: Dict[str, Any] = field(default_factory=dict)
    splits_dir: str | None = None
    val_fraction: float = 0.1
    split_seed: int = 42
    temporal_pairs: bool = False
    pair_stride_candidates: tuple[int, ...] = tuple()
    pair_max_tries: int = 8


@dataclass
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 4
    eval_batch_size: int | None = None
    num_workers: int = 4
    device: str = "cuda"
    mixed_precision: bool = True
    log_interval: int = 20
    ckpt_interval: int = 1
    eval_interval: int = 1
    output_dir: str = "outputs"
    grad_clip: float | None = None
    max_checkpoints: int = 5
    ema_decay: float | None = None
    progressive_resolution: Optional[List[Dict[str, Any]]] = None
    disable_mixer_steps: int = 0
    eval_use_ema: bool = True
    finetune: bool = False
    train_temporal_only: bool = False
    use_static_graph: bool = True
    save_latest: bool = True


@dataclass
class OptimConfig:
    lr: float = 5e-5
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_epochs: int = 1
    scheduler: Dict[str, Any] | str = field(default_factory=lambda: {"type": "none"})
    min_lr: float = 0.0
    warmup_start_factor: float = 0.1
    reset_scheduler_on_resume: bool = False


@dataclass
class TaskConfig:
    include_semseg: bool = True
    include_depth: bool = True
    include_edge: bool = True
    include_normals: bool = True
    include_plane: bool = False
    include_confidence: bool = False
    edge_pos_weight: float = 0.95
    intermediate_supervision: bool = False

    def active_tasks(self) -> list[str]:
        tasks: list[str] = []
        if self.include_semseg:
            tasks.append("semseg")
        if self.include_depth:
            tasks.append("depth")
        if self.include_edge:
            tasks.append("edge")
        if self.include_normals:
            tasks.append("normals")
        if self.include_plane:
            tasks.append("plane")
        if self.include_confidence:
            tasks.append("confidence")
        return tasks


@dataclass
class LossConfig:
    scheme: str = "log"
    weights: Dict[str, float] = field(
        default_factory=lambda: {"semseg": 1.0, "depth": 1.0, "edge": 1.0, "normals": 1.0}
    )
    dwa: bool = False
    dwa_temperature: float = 2.0
    consistency_depth_edge: float = 0.0
    consistency_sem_normals: float = 0.0
    consistency_depth_normals: float = 0.0
    consistency_sem_edge: float = 0.0
    warmup_steps: int = 0
    focal_for_edges: bool = False
    coupling: Dict[str, float] = field(default_factory=dict)
    geom_consistency_weight: float = 0.5
    use_uncertainty_balancer: bool = True
    depth_scale_weight: float = 0.0
    depth_coarse_weight: float = 0.0
    depth_offset_weight: float = 0.0
    depth_bin_weight: float = 0.0
    edge_dice_weight: float = 0.0
    depth_edge_weight: float = 0.0
    sem_edge_entropy_weight: float = 0.0
    grad_corr_weight: float = 0.0
    temporal_bidirectional: bool = False
    temporal_feat_l1_weight: float = 0.0
    temporal_mask_entropy_weight: float = 0.0
    temporal_kl_weight: float = 0.0
    temporal_kl_warmup_epochs: int = 0
    temporal_tau_base: float = 0.03
    temporal_tau_slope: float = 0.01
    temporal_min_stable_ratio: float = 0.05
    temporal_weak_ratio: float = 0.15
    temporal_pose_noise_rot_deg: float = 0.0
    temporal_pose_noise_trans_m: float = 0.0


@dataclass
class ModelConfigSection:
    arch: str = "m2h_mx_b"
    flavor: str = "default"
    num_classes: Optional[int] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None
    depth_bins: int = 48
    channels: Optional[int] = None
    film_rank: Optional[int] = None
    energy_weight: Optional[float] = None
    attn: Dict[str, Any] = field(default_factory=lambda: {"backend": "sdpa"})
    export_mode: bool = False


@dataclass
class M2H_MX_ConfigSection:
    """Configuration specific to M2H-MX."""

    decoder_dim: int = 256
    num_seg_classes: int = 40
    backbone_lr_scale: float = 0.1
    backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    backbone_type: str = "dinov3"
    backbone_id: str | None = None
    backbone_weights_path: str | None = None
    freeze_backbone: bool = False
    ltc_window_size: int = 4
    memory_num_slots: int = 4
    hm_d_state: int = 32
    hm_drop_path: float = 0.1
    gtf_extra_levels: int = 1
    train_last_n_blocks: int = 1
    intermediate_layer_indices: List[int] | None = None
    aux_weights: Dict[str, float] = field(
        default_factory=lambda: {"semseg": 0.3, "depth": 0.3, "edge": 0.1, "normals": 0.0}
    )
    consistency_dn: float = 0.5
    consistency_se: float = 0.2
    depth_aux_weight: float = 0.3
    edge_refine_threshold: float | None = 0.6
    edge_refine_strength: float = 0.15
    num_register_tokens: int = 4
    use_rgm: bool = True
    feed_register_tokens: bool = True
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    use_ctm: bool = True
    use_msca: bool = True
    use_wandb: bool = False
    wandb_project: str = "m2h_mx"
    wandb_group: str | None = None
    wandb_run_name: str | None = None
    wandb_tags: List[str] = field(default_factory=list)
    depth_bins: int = 64


@dataclass
class ValidationConfig:
    interval_steps: int = 0
    save_best_on: List[str] = field(default_factory=list)
    keep_only_best_checkpoint: bool = False
    save_best_weights_copy: bool = True


@dataclass
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    optimization: OptimConfig = field(default_factory=OptimConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    model: ModelConfigSection = field(default_factory=ModelConfigSection)
    m2h_mx: M2H_MX_ConfigSection | None = None
    validation: ValidationConfig | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset.__dict__,
            "training": self.training.__dict__,
            "optimization": self.optimization.__dict__,
            "tasks": self.tasks.__dict__,
            "loss": self.loss.__dict__,
            "model": self.model.__dict__,
            "m2h_mx": self.m2h_mx.__dict__ if self.m2h_mx else None,
            "validation": self.validation.__dict__ if self.validation else None,
        }


def _coerce_dataclass(cls, values: Optional[Mapping[str, Any]]) -> Any:
    if values is None:
        return cls()
    kwargs: MutableMapping[str, Any] = dict(values)
    if cls is DatasetConfig and "image_size" in kwargs:
        kwargs["image_size"] = _as_tuple(kwargs["image_size"])
    if cls is DatasetConfig:
        if "intrinsics" in kwargs and kwargs["intrinsics"] is not None:
            kwargs["intrinsics"] = dict(kwargs["intrinsics"])
        if "canonical_intrinsics" in kwargs and kwargs["canonical_intrinsics"] is not None:
            kwargs["canonical_intrinsics"] = dict(kwargs["canonical_intrinsics"])
        if "pair_stride_candidates" in kwargs and kwargs["pair_stride_candidates"] is not None:
            kwargs["pair_stride_candidates"] = tuple(int(v) for v in kwargs["pair_stride_candidates"])
    if cls is OptimConfig and "betas" in kwargs:
        kwargs["betas"] = tuple(kwargs["betas"])
    if cls is LossConfig and "weights" in kwargs:
        kwargs["weights"] = dict(kwargs["weights"])
    if cls is ModelConfigSection:
        kwargs["attn"] = dict(kwargs.get("attn") or {"backend": "sdpa"})
    if cls is M2H_MX_ConfigSection:
        if "wandb_tags" in kwargs and kwargs["wandb_tags"] is not None:
            kwargs["wandb_tags"] = [str(tag) for tag in kwargs["wandb_tags"]]
        if "backbone_type" in kwargs and kwargs["backbone_type"] is not None:
            kwargs["backbone_type"] = str(kwargs["backbone_type"]).lower()
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file '{path}' not found.")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle) or {}

    dataset = _coerce_dataclass(DatasetConfig, raw_cfg.get("dataset"))
    training = _coerce_dataclass(TrainingConfig, raw_cfg.get("training"))
    optim = _coerce_dataclass(OptimConfig, raw_cfg.get("optimization"))
    tasks = _coerce_dataclass(TaskConfig, raw_cfg.get("tasks"))
    loss = _coerce_dataclass(LossConfig, raw_cfg.get("loss"))
    model = _coerce_dataclass(ModelConfigSection, raw_cfg.get("model"))

    # Legacy alias: older internal configs used a top-level "hmx" section.
    m2h_mx_raw = raw_cfg.get("m2h_mx", raw_cfg.get("hmx"))
    m2h_mx = _coerce_dataclass(M2H_MX_ConfigSection, m2h_mx_raw) if m2h_mx_raw is not None else M2H_MX_ConfigSection()
    validation_raw = raw_cfg.get("validation")
    validation = _coerce_dataclass(ValidationConfig, validation_raw) if validation_raw is not None else None

    if model.num_classes is None:
        model.num_classes = dataset.num_classes
    if model.min_depth is None:
        model.min_depth = dataset.min_depth
    if model.max_depth is None:
        model.max_depth = dataset.max_depth
    if model.channels is None:
        model.channels = 256
    if model.film_rank is None:
        model.film_rank = 8
    if model.energy_weight is None:
        model.energy_weight = 1e-4

    return ExperimentConfig(
        dataset=dataset,
        training=training,
        optimization=optim,
        tasks=tasks,
        loss=loss,
        model=model,
        m2h_mx=m2h_mx,
        validation=validation,
    )


__all__ = [
    "DatasetConfig",
    "TrainingConfig",
    "OptimConfig",
    "TaskConfig",
    "LossConfig",
    "ModelConfigSection",
    "M2H_MX_ConfigSection",
    "ValidationConfig",
    "ExperimentConfig",
    "load_config",
]
