# Weights

Model-only weights are the expected public-release artifact. Use this directory for state dictionaries without optimizer, scheduler, gradient scaler, or EMA state.

The public weights are hosted on Hugging Face:

```text
https://huggingface.co/Bavantha11/m2h-mx
```

Download all released weights from the repository root:

```bash
python3 scripts/download_weights.py --verify
```

Download a single artifact if needed:

```bash
python3 scripts/download_weights.py --dataset nyudv2 --backbone large --verify
```

Expected filenames:

```text
weights/nyudv2/m2h_mx_l_nyudv2_weights.pt
weights/nyudv2/m2h_mx_b_nyudv2_weights.pt
weights/scannet/m2h_mx_l_scannet_weights.pt
weights/scannet/m2h_mx_b_scannet_weights.pt
weights/cityscapes/m2h_mx_l_cityscapes_weights.pt
```

Known paper-result entries:

| Dataset | Variant | Config | Weights | Paper result |
| --- | --- | --- | --- | --- |
| NYUDv2 | M2H-MX-L | `configs/nyudv2/m2h_mx_l.yaml` | `weights/nyudv2/m2h_mx_l_nyudv2_weights.pt` | mIoU 65.60, depth RMSE 0.3800 |
| NYUDv2 | M2H-MX-B | `configs/nyudv2/m2h_mx_b.yaml` | `weights/nyudv2/m2h_mx_b_nyudv2_weights.pt` | mIoU 61.80, depth RMSE 0.4170 |
| ScanNet | M2H-MX-L | `configs/scannet/m2h_mx_l.yaml` | `weights/scannet/m2h_mx_l_scannet_weights.pt` | ScanNet25k mIoU 76.10, depth RMSE 0.2210; Mono-Hydra + M2H-MX ATE 6.91 cm |
| Cityscapes | M2H-MX-L | `configs/cityscapes/m2h_mx_l.yaml` | `weights/cityscapes/m2h_mx_l_cityscapes_weights.pt` | mIoU 82.28, disparity RMSE 3.89 |

`weights/scannet/m2h_mx_b_scannet_weights.pt` is included as a released base-variant artifact when available, but it is not a primary paper-result entry in the provided paper PDF.

Evaluate weights with:

```bash
python3 eval.py --dataset nyudv2 --backbone large --checkpoint auto
```

`--checkpoint auto` resolves to `weights/...` by default and disables EMA evaluation because weights-only files do not carry EMA state.
