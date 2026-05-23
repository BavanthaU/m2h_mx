# M2H-MX

**Multi-Task Semantic and Geometric Perception for Real-Time Monocular 3D Scene Graph Construction**

M2H-MX is the dense monocular perception front end used in our ICRA 2026 work. It takes a single RGB image and predicts the signals needed by a metric-semantic mapping system: depth and semantic labels. During training, it also uses surface normals and edges as auxiliary tasks to make the shared representation sharper around geometry and object boundaries.

> Reliable robot autonomy requires spatial representations that ground semantic understanding in metric geometry.

M2H-MX does not directly predict a 3D scene graph. It produces stronger dense evidence for Mono-Hydra++ or a compatible mapping backend, which then fuses predictions over time and builds the metric-semantic map and scene graph.

![M2H-MX deployed in the Mono-Hydra++ metric-semantic mapping pipeline](figures/mono_hydra_m2h_mx_pipeline.png)

## Highlights

- **Multi-task outputs:** depth/disparity, semantic segmentation, surface normals, and edges.
- **Deployment outputs:** depth and semantics are passed to the mapping backend.
- **Backbones:** `M2H-MX-L` uses DINOv3 ViT-Large; `M2H-MX-B` uses DINOv3 ViT-Base.
- **Core design:** DINOv3 feature adaptation, token reassembly, register-guided Mamba decoding, task adaptors, cross-task mixing, and multi-scale convolutional attention.
- **Datasets:** NYUDv2, ScanNet, and Cityscapes.

![M2H-MX network architecture](figures/m2h_mx_network_architecture.png)

## NYUDv2 Results

The table below follows the NYUDv2 comparison reported in the paper. M2H-MX-L improves over the strongest listed multi-task baseline, M2H, by **+4.06 mIoU** and reduces depth RMSE by **9.4%**.

| Method | Semantic mIoU ↑ | Depth RMSE ↓ |
| --- | ---: | ---: |
| TaskPrompter | 55.30 | 0.5152 |
| MQTransformer | 54.84 | 0.5325 |
| MTMamba | 55.82 | 0.5066 |
| InvPT-B / MTPD-C | 54.86 | 0.5150 |
| MLoRE | 55.96 | 0.5076 |
| MTMamba++ | 57.01 | 0.4818 |
| M2H | 61.54 | 0.4196 |
| **M2H-MX-B** | **61.80** | **0.4170** |
| **M2H-MX-L** | **65.60** | **0.3800** |

Other paper results included in this release:

| Dataset | Variant | Result |
| --- | --- | --- |
| Cityscapes | M2H-MX-L | 82.28 mIoU, 3.89 disparity RMSE |
| ScanNet25k | M2H-MX-L | 76.10 mIoU, 0.2210 depth RMSE |
| ScanNet deployment | Mono-Hydra++ with M2H-MX | 6.91 cm average ATE on the selected ScanNet sequences |

## Installation

```bash
git clone https://github.com/BavanthaU/m2h_mx.git
cd m2h_mx
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA driver before training or evaluation.

## Weights

The GitHub repository does not store large `.pt` files. Public model-only weights are hosted on Hugging Face:

```text
https://huggingface.co/Bavantha11/m2h-mx
```

Download all released weights:

```bash
python3 scripts/download_weights.py --verify
```

The command creates this layout:

```text
weights/nyudv2/m2h_mx_l_nyudv2_weights.pt
weights/nyudv2/m2h_mx_b_nyudv2_weights.pt
weights/scannet/m2h_mx_l_scannet_weights.pt
weights/scannet/m2h_mx_b_scannet_weights.pt
weights/cityscapes/m2h_mx_l_cityscapes_weights.pt
```

These files are model state dictionaries only. Full training checkpoints are not required for evaluation; if you have one, place it under `checkpoints/` and pass `--full-checkpoint`.

## Datasets

Default dataset roots are relative to the repository:

```text
data/NYUDv2
data/scannet
data/cityscapes
```

See [docs/dataset_layouts.md](docs/dataset_layouts.md) for the expected folder layouts and split files.

## Evaluation

Set dataset roots first:

```bash
export NYUDV2_ROOT=/path/to/NYUDv2
export SCANNET_ROOT=/path/to/scannet
export CITYSCAPES_ROOT=/path/to/cityscapes
```

Evaluate the NYUDv2 models:

```bash
python3 eval.py --dataset nyudv2 --backbone large --data-root "$NYUDV2_ROOT" --checkpoint auto
python3 eval.py --dataset nyudv2 --backbone base --data-root "$NYUDV2_ROOT" --checkpoint auto
```

Evaluate all released configs:

```bash
bash scripts/eval_all.sh --checkpoint auto
```

`--checkpoint auto` resolves to the model-only files in `weights/`. To evaluate a full checkpoint instead, add `--full-checkpoint`.

## Training

```bash
python3 train.py --dataset nyudv2 --backbone large --data-root "$NYUDV2_ROOT"
python3 train.py --dataset scannet --backbone large --data-root "$SCANNET_ROOT"
python3 train.py --dataset cityscapes --backbone large --data-root "$CITYSCAPES_ROOT"
```

Fine-tune from released weights:

```bash
python3 train.py --dataset nyudv2 --backbone large --data-root "$NYUDV2_ROOT" --resume auto
```

## Configs

```text
configs/nyudv2/m2h_mx_l.yaml
configs/nyudv2/m2h_mx_b.yaml
configs/scannet/m2h_mx_l.yaml
configs/scannet/m2h_mx_b.yaml
configs/cityscapes/m2h_mx_l.yaml
```

## Citation

If you use this code, models, or results in your research, please consider citing our M2H-MX and Mono-Hydra++ papers.

```bibtex
@misc{udugama2026m2hmxmultitaskdensevisual,
  title={M2H-MX: Multi-Task Semantic and Geometric Perception for Real-Time Monocular 3D Scene Graph Construction},
  author={U. V. B. L. Udugama and George Vosselman and Francesco Nex},
  year={2026},
  eprint={2603.29236},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2603.29236},
}

@misc{udugama2026monohydrarealtimemonocularscene,
  title={Mono-Hydra++: Real-Time Monocular Scene Graph Construction with Multi-Task Learning for 3D Indoor Mapping},
  author={U. V. B. L. Udugama and George Vosselman and Francesco Nex},
  year={2026},
  eprint={2605.17661},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2605.17661},
}
```
