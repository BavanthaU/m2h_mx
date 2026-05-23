# M2H-MX: Multi-Task Semantic and Geometric Perception for Real-Time Monocular 3D Scene Graph Construction

This repository contains the public code release for **M2H-MX**, the monocular dense perception front end used in the ICRA 2026 paper:

**M2H-MX: Multi-Task Semantic and Geometric Perception for Real-Time Monocular 3D Scene Graph Construction**

M2H-MX predicts dense metric depth and semantic labels from monocular RGB frames. These predictions are integrated with IMU-assisted odometry in the Mono-Hydra++ real-time metric-semantic mapping pipeline for downstream 3D scene graph construction. Surface normals and edges are auxiliary training heads used to improve geometric and semantic consistency. At deployment, only depth and semantics are passed to Mono-Hydra++ or a compatible mapping backend. The network itself does not directly predict the scene graph.

![M2H-MX deployed in the Mono-Hydra++ metric-semantic mapping pipeline](figures/mono_hydra_m2h_mx_pipeline.png)

The figure above shows the deployment role of M2H-MX: monocular RGB is processed on the GPU to produce depth and semantics, while the CPU-side Mono-Hydra++ backend uses predicted depth, semantics, and IMU-assisted odometry to build the metric-semantic mesh and downstream 3D scene graph.

## Architecture

![M2H-MX network architecture](figures/m2h_mx_network_architecture.png)

The released architecture combines:

- DINOv3 encoder with Memory-Efficient Vision Transformer blocks and LoRA adaptation in the final transformer blocks.
- Token reassembly and pyramid construction for dense prediction.
- Register-Gated Mamba blocks for register-guided multi-scale decoding.
- Task Adaptors for task-specific feature specialization.
- Directed Cross-Task Mixing and Multi-Scale Convolutional Attention.
- Dense heads for semantics, depth, surface normals, and edges.

The mapping outputs are semantic logits and metric depth. NYUDv2 uses all four heads during training. Cityscapes and ScanNet use only depth and semantics, which are the outputs required by the spatial perception pipeline.

## Model Variants

- **M2H-MX-L**: DINOv3-ViT-L backbone, decoder width 256, Mamba state size 32, four register tokens, and 64 depth bins.
- **M2H-MX-B**: DINOv3-ViT-B backbone with the same decoder, heads, and training protocol.

Released configs are provided for NYUDv2, ScanNet, and Cityscapes. Cityscapes currently includes the large variant.

## Paper Results

Dense perception results from the paper:

| Dataset | Variant | Semantic mIoU ↑ | Depth/Disparity RMSE ↓ |
| --- | --- | ---: | ---: |
| NYUDv2 | M2H-MX-B | 61.80 | 0.4170 |
| NYUDv2 | M2H-MX-L | 65.60 | 0.3800 |
| Cityscapes | M2H-MX-L | 82.28 | 3.89 |

For ScanNet deployment, the paper uses a ScanNet25k-trained M2H-MX-L model with 76.10 mIoU and 0.2210 depth RMSE before integration into Mono-Hydra++. On the selected ScanNet sequences used in the paper, Mono-Hydra++ with M2H-MX reduces average ATE from 17.59 cm for monocular GO-SLAM to 6.91 cm.

Runtime and complexity reported in the paper:

| Variant | Active heads | Parameters (M) | GFLOPs |
| --- | ---: | ---: | ---: |
| M2H-MX-B | 4 | 134.26 | 322.67 |
| M2H-MX-L | 2 | 332.03 | 371.76 |
| M2H-MX-L | 4 | 353.53 | 491.91 |

The asynchronous perception-to-mapping loop runs at 25-30 Hz at 640x480 on an RTX 4080 Super. TensorRT FP16 deployment on Jetson Orin NX 16 GB reaches 25.53 FPS at 192x256 with 39.02 ms mean GPU compute time.

## Installation

```bash
git clone https://github.com/BavanthaU/m2h_mx.git
cd m2h_mx
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA driver before running training or evaluation.

## Datasets

Supported datasets:

- NYUDv2
- ScanNet
- Cityscapes

Default roots are relative to the repository:

```text
data/NYUDv2
data/scannet
data/cityscapes
```

See [docs/dataset_layouts.md](docs/dataset_layouts.md) for expected folder layouts and split files.

## Weights And Checkpoints

Large `.pt`, `.pth`, `.ckpt`, and `.safetensors` files are intentionally excluded from Git. The public release assumes **model-only weights** are the distributed artifact, hosted separately on Hugging Face:

```text
https://huggingface.co/Bavantha11/m2h-mx
```

Download all released weights into the expected local layout with:

```bash
python3 scripts/download_weights.py --verify
```

The downloaded files are placed under `weights/` using the filenames documented in [weights/README.md](weights/README.md). These are plain model state dictionaries used for evaluation, fine-tuning, and downstream deployment.

Full training checkpoints are optional internal artifacts because they are much larger and may include optimizer, scheduler, scaler, EMA state, and epoch metadata. If you have them, place them under `checkpoints/` and pass `--full-checkpoint`.

## Evaluation

Evaluate the released large NYUDv2 model after placing the weights:

```bash
python3 eval.py --dataset nyudv2 --backbone large --checkpoint auto
```

Other datasets:

```bash
python3 eval.py --dataset scannet --backbone large --checkpoint auto
python3 eval.py --dataset scannet --backbone base --checkpoint auto
python3 eval.py --dataset cityscapes --backbone large --checkpoint auto
```

The `auto` path resolves to `weights/...` by default. To evaluate an optional full checkpoint instead:

```bash
python3 eval.py --dataset nyudv2 --backbone large --checkpoint auto --full-checkpoint
```

Override the dataset root if your data lives elsewhere:

```bash
python3 eval.py --dataset nyudv2 --backbone large --data-root /path/to/NYUDv2
```

## Training And Fine-Tuning

Train or fine-tune from a config:

```bash
python3 train.py --dataset nyudv2 --backbone large --data-root /path/to/NYUDv2
python3 train.py --dataset scannet --backbone base --data-root /path/to/scannet
python3 train.py --dataset cityscapes --backbone large --data-root /path/to/cityscapes
```

Initialize fine-tuning from released weights:

```bash
python3 train.py --dataset nyudv2 --backbone large --resume auto
```

Resume from an optional full training checkpoint:

```bash
python3 train.py --dataset nyudv2 --backbone large --resume auto --full-checkpoint
```

Run the lower-level entry point directly:

```bash
python3 main.py --config configs/nyudv2/m2h_mx_l.yaml
python3 main.py --config configs/nyudv2/m2h_mx_l.yaml --eval-only --resume weights/nyudv2/m2h_mx_l_nyudv2_weights.pt --no-eval-use-ema
```

## Configs

Public configs use the `m2h_mx` package and naming convention:

```text
configs/nyudv2/m2h_mx_l.yaml
configs/nyudv2/m2h_mx_b.yaml
configs/scannet/m2h_mx_l.yaml
configs/scannet/m2h_mx_b.yaml
configs/cityscapes/m2h_mx_l.yaml
```

Default output directories follow:

```text
outputs/nyudv2_m2h_mx_l
outputs/nyudv2_m2h_mx_b
outputs/scannet_m2h_mx_l
outputs/scannet_m2h_mx_b
outputs/cityscapes_m2h_mx_l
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
