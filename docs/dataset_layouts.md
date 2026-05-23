# Dataset Layouts

All dataset roots can be overridden with `--data-root` in `train.py`, `eval.py`, and `test.py`.

## NYUDv2

Default root:

```text
data/NYUDv2
```

Expected layout:

```text
data/NYUDv2/
  images/
  depth/
  segmentation/
  edge/
  normals/
  gt_sets/
    train.txt
    val.txt
```

NYUDv2 configs train semantics, depth, surface normals, and edges. Depth and semantics are the deployment outputs; normals and edges are auxiliary training heads.

## ScanNet

Default root:

```text
data/scannet
```

Expected layout:

```text
data/scannet/
  tasks/
    scannet_frames_25k/
      scene*/
        color/
        depth/
        label-filt/
  scannetv2_train.txt
  scannetv2_val.txt
```

The included ScanNet configs train dense semantics and depth.

## Cityscapes

Default root:

```text
data/cityscapes
```

Expected layout:

```text
data/cityscapes/
  leftImg8bit/
    train/
    val/
  gtFine/
    train/
    val/
  crestereo_disparity/
    train/
    val/
```

The Cityscapes config uses semantic labels and disparity-derived depth. The default config crops the bottom region with `crop_bottom`.
