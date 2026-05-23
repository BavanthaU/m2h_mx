# Dataset Placement

This release keeps dataset loaders and optional split files under `data/`, but it does not bundle raw datasets.

You can either place datasets under this folder to match the default config paths:

```text
data/NYUDv2
data/scannet
data/cityscapes
```

or pass an explicit root:

```bash
python3 eval.py --dataset nyudv2 --data-root /path/to/NYUDv2
```
