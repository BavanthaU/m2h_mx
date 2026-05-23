#!/usr/bin/env python3
"""Download public M2H-MX model-only weights from Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


DEFAULT_REPO_ID = "Bavantha11/m2h-mx"

WEIGHTS = {
    ("nyudv2", "large"): {
        "path": "weights/nyudv2/m2h_mx_l_nyudv2_weights.pt",
        "sha256": "b2390b484688d0b2d4c84d6819091a7126f96dd036a7121b4bf838da47350219",
    },
    ("nyudv2", "base"): {
        "path": "weights/nyudv2/m2h_mx_b_nyudv2_weights.pt",
        "sha256": "18439f6693be95b8281a4dfd2c4d1574941a8d10c74b50d972450a262c0cfc9f",
    },
    ("scannet", "large"): {
        "path": "weights/scannet/m2h_mx_l_scannet_weights.pt",
        "sha256": "007e454ea6309ec5c46adb7335ed4b82ed6d902a4ebf117be61be8490af6ee7d",
    },
    ("scannet", "base"): {
        "path": "weights/scannet/m2h_mx_b_scannet_weights.pt",
        "sha256": "ccde93eaee62241a6f6b34a1c404db4d49ab640c812a21c3d7ebc3cd2e75e6bd",
    },
    ("cityscapes", "large"): {
        "path": "weights/cityscapes/m2h_mx_l_cityscapes_weights.pt",
        "sha256": "097c6e7ff9abf66cf346de10113835f29e3423b434c1b9120b73b6a92f0c59c3",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download public M2H-MX model-only weights from Hugging Face."
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face model repository ID. Default: {DEFAULT_REPO_ID}",
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "nyudv2", "scannet", "cityscapes"],
        default="all",
        help="Dataset weights to download. Default: all",
    )
    parser.add_argument(
        "--backbone",
        choices=["all", "large", "base"],
        default="all",
        help="Backbone variant to download. Default: all",
    )
    parser.add_argument(
        "--local-dir",
        default=".",
        help="Repository root where the weights/ directory should be created. Default: current directory",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing local weight files.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA256 checksums after download.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_weights(dataset: str, backbone: str) -> list[tuple[tuple[str, str], dict[str, str]]]:
    selected = []
    for key, meta in WEIGHTS.items():
        ds_name, backbone_name = key
        if dataset != "all" and ds_name != dataset:
            continue
        if backbone != "all" and backbone_name != backbone:
            continue
        selected.append((key, meta))
    return selected


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir).expanduser().resolve()
    entries = selected_weights(args.dataset, args.backbone)

    if not entries:
        raise SystemExit(
            f"No released weights match dataset={args.dataset!r} and backbone={args.backbone!r}."
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required. Install it with: pip install huggingface_hub"
        ) from exc

    for (dataset_name, backbone_name), meta in entries:
        remote_path = meta["path"]
        destination = local_dir / remote_path

        if destination.exists() and not args.force:
            print(f"skip existing {destination}")
        else:
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            destination.parent.mkdir(parents=True, exist_ok=True)
            print(f"download {dataset_name}/{backbone_name}: {remote_path}")
            hf_hub_download(
                repo_id=args.repo_id,
                repo_type="model",
                filename=remote_path,
                local_dir=local_dir,
            )

        if args.verify:
            actual_sha = sha256_file(destination)
            expected_sha = meta["sha256"]
            if actual_sha != expected_sha:
                raise SystemExit(
                    f"checksum mismatch for {destination}: expected {expected_sha}, got {actual_sha}"
                )
            print(f"verified {destination}")


if __name__ == "__main__":
    main()
