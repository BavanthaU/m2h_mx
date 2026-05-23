#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${NYUDV2_ROOT:?Set NYUDV2_ROOT to the NYUDv2 dataset root.}"
: "${SCANNET_ROOT:?Set SCANNET_ROOT to the ScanNet dataset root.}"
: "${CITYSCAPES_ROOT:?Set CITYSCAPES_ROOT to the Cityscapes dataset root.}"

python3 "$ROOT_DIR/eval.py" --dataset nyudv2 --backbone large --data-root "$NYUDV2_ROOT" "$@"
python3 "$ROOT_DIR/eval.py" --dataset nyudv2 --backbone base --data-root "$NYUDV2_ROOT" "$@"
python3 "$ROOT_DIR/eval.py" --dataset scannet --backbone large --data-root "$SCANNET_ROOT" "$@"
python3 "$ROOT_DIR/eval.py" --dataset scannet --backbone base --data-root "$SCANNET_ROOT" "$@"
python3 "$ROOT_DIR/eval.py" --dataset cityscapes --backbone large --data-root "$CITYSCAPES_ROOT" "$@"
