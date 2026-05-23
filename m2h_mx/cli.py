from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]

RELEASES: dict[str, dict[str, dict[str, str]]] = {
    "nyudv2": {
        "large": {
            "config": "configs/nyudv2/m2h_mx_l.yaml",
            "checkpoint": "checkpoints/nyudv2/m2h_mx_l_nyudv2_full.pt",
            "weights": "weights/nyudv2/m2h_mx_l_nyudv2_weights.pt",
            "paper_split": "val",
        },
        "base": {
            "config": "configs/nyudv2/m2h_mx_b.yaml",
            "checkpoint": "checkpoints/nyudv2/m2h_mx_b_nyudv2_full.pt",
            "weights": "weights/nyudv2/m2h_mx_b_nyudv2_weights.pt",
            "paper_split": "val",
        },
    },
    "scannet": {
        "large": {
            "config": "configs/scannet/m2h_mx_l.yaml",
            "checkpoint": "checkpoints/scannet/m2h_mx_l_scannet_full.pt",
            "weights": "weights/scannet/m2h_mx_l_scannet_weights.pt",
            "paper_split": "val",
        },
        "base": {
            "config": "configs/scannet/m2h_mx_b.yaml",
            "checkpoint": "checkpoints/scannet/m2h_mx_b_scannet_full.pt",
            "weights": "weights/scannet/m2h_mx_b_scannet_weights.pt",
            "paper_split": "val",
        },
    },
    "cityscapes": {
        "large": {
            "config": "configs/cityscapes/m2h_mx_l.yaml",
            "checkpoint": "checkpoints/cityscapes/m2h_mx_l_cityscapes_full.pt",
            "weights": "weights/cityscapes/m2h_mx_l_cityscapes_weights.pt",
            "paper_split": "val",
        },
    },
}


def _resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _write_runtime_config(cfg: dict[str, Any], tmp_dir: Path, source_name: str) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / source_name
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return path


def _config_with_overrides(args: argparse.Namespace, config_path: Path, tmp_dir: Path) -> Path:
    cfg = _load_config(config_path)
    dataset_cfg = cfg.setdefault("dataset", {})
    training_cfg = cfg.setdefault("training", {})
    optimization_cfg = cfg.setdefault("optimization", {})

    changed = False
    if args.data_root:
        dataset_cfg["root"] = str(Path(args.data_root).expanduser())
        changed = True
    if args.epochs is not None:
        training_cfg["epochs"] = int(args.epochs)
        changed = True
    if args.batch_size is not None:
        training_cfg["batch_size"] = int(args.batch_size)
        changed = True
    if args.eval_batch_size is not None:
        training_cfg["eval_batch_size"] = int(args.eval_batch_size)
        changed = True
    if args.num_workers is not None:
        training_cfg["num_workers"] = int(args.num_workers)
        changed = True
    if args.device:
        training_cfg["device"] = args.device
        changed = True
    if args.mixed_precision is not None:
        training_cfg["mixed_precision"] = bool(args.mixed_precision)
        changed = True
    if args.lr is not None:
        optimization_cfg["lr"] = float(args.lr)
        changed = True

    if not changed:
        return config_path
    return _write_runtime_config(cfg, tmp_dir, config_path.name)


def _checkpoint_for(args: argparse.Namespace, preset: dict[str, str], mode: str) -> str:
    raw = args.resume if mode == "train" else args.checkpoint
    if not raw:
        return ""
    if raw == "auto":
        key = "checkpoint" if getattr(args, "full_checkpoint", False) else "weights"
        return str(_resolve(preset[key]))
    return str(_resolve(raw))


def build_parser(mode: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"M2H-MX {mode} launcher.")
    parser.add_argument("--dataset", choices=sorted(RELEASES), required=True)
    parser.add_argument("--backbone", choices=("large", "base"), default="large", help="Released DINOv3 backbone variant.")
    parser.add_argument("--config", default="", help="Optional custom YAML config.")
    parser.add_argument("--data-root", default="", help="Override dataset root path.")
    parser.add_argument("--output-dir", default="", help="Override output directory.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default="")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", default="")
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-entity", default="")

    if mode == "train":
        parser.add_argument("--resume", default="", help="Model weights/checkpoint to initialize from, or 'auto'.")
        parser.add_argument(
            "--full-checkpoint",
            action="store_true",
            help="Resolve --resume auto to the optional full checkpoint path instead of the default weights path.",
        )
    else:
        parser.add_argument("--checkpoint", default="auto", help="Weights/checkpoint file to evaluate, or 'auto'.")
        parser.add_argument(
            "--weights-only",
            action="store_true",
            default=True,
            help="Use the weights-only state dict for auto loading. This is the default public-release behavior.",
        )
        parser.add_argument(
            "--full-checkpoint",
            dest="full_checkpoint",
            action="store_true",
            help="Resolve --checkpoint auto to the optional full checkpoint path instead of the default weights path.",
        )
        parser.add_argument("--split", default="", help="Evaluation split. Defaults to the paper split for the dataset.")
        parser.add_argument("--eval-use-ema", action="store_true", default=None)
        parser.add_argument("--no-eval-use-ema", dest="eval_use_ema", action="store_false")

    return parser


def run(mode: str) -> int:
    parser = build_parser(mode)
    args, passthrough = parser.parse_known_args()
    variants = RELEASES[args.dataset]
    if args.backbone not in variants:
        parser.error(f"{args.dataset} does not include a released DINOv3-{args.backbone.title()} artifact.")
    preset = variants[args.backbone]
    config_path = _resolve(args.config or preset["config"])

    with tempfile.TemporaryDirectory(prefix="m2h_cfg_") as tmp:
        runtime_config = _config_with_overrides(args, config_path, Path(tmp))
        cmd = [sys.executable, str(ROOT / "main.py"), "--config", str(runtime_config)]

        checkpoint = _checkpoint_for(args, preset, mode)
        if checkpoint:
            cmd.extend(["--resume", checkpoint])
        if args.output_dir:
            cmd.extend(["--output-dir", str(Path(args.output_dir).expanduser())])
        if mode != "train":
            split = args.split or preset["paper_split"]
            cmd.extend(["--eval-only", "--split", split])
            if args.eval_use_ema is True:
                cmd.append("--eval-use-ema")
            elif args.eval_use_ema is False or not args.full_checkpoint:
                cmd.append("--no-eval-use-ema")
        if args.distributed:
            cmd.append("--distributed")
        if args.use_wandb:
            cmd.append("--use-wandb")
        if args.wandb_project:
            cmd.extend(["--wandb-project", args.wandb_project])
        if args.wandb_run_name:
            cmd.extend(["--wandb-run-name", args.wandb_run_name])
        if args.wandb_entity:
            cmd.extend(["--wandb-entity", args.wandb_entity])
        cmd.extend(passthrough)
        return subprocess.call(cmd, cwd=ROOT)


__all__ = ["run"]
