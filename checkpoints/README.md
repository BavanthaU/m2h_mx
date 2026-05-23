# Optional Full Checkpoints

The public release is designed around model-only weights in `weights/`. Full training checkpoints are optional internal artifacts because they are much larger and may contain optimizer state, scheduler state, gradient scaler state, EMA state, and epoch metadata.

If you have full checkpoints, use these optional filenames:

```text
checkpoints/nyudv2/m2h_mx_l_nyudv2_full.pt
checkpoints/nyudv2/m2h_mx_b_nyudv2_full.pt
checkpoints/scannet/m2h_mx_l_scannet_full.pt
checkpoints/scannet/m2h_mx_b_scannet_full.pt
checkpoints/cityscapes/m2h_mx_l_cityscapes_full.pt
```

Evaluate a full checkpoint explicitly with:

```bash
python3 eval.py --dataset nyudv2 --backbone large --checkpoint auto --full-checkpoint
```

Do not assume GitHub will preserve hard links. Large checkpoint files should be distributed through Git LFS or external release assets, not committed as normal Git blobs.
