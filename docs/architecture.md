# Architecture

M2H-MX is a monocular dense perception front end. It predicts dense metric depth and semantic labels from RGB images for metric-semantic mapping. Surface normals and edges are auxiliary training outputs used to regularize dense representations and improve consistency.

![M2H-MX network architecture](../figures/m2h_mx_network_architecture.png)

## Pipeline

1. **DINOv3 encoder** extracts ViT token features with Memory-Efficient Vision Transformer blocks. The released variants use DINOv3-ViT-B for M2H-MX-B and DINOv3-ViT-L for M2H-MX-L.
2. **LoRA adaptation** adapts the later transformer blocks without fully retraining the encoder. In the reported M2H-MX-L setup, LoRA is applied to the final 12 backbone blocks with rank 16, alpha 32, and dropout 0.05.
3. **Token reassembly** converts intermediate ViT tokens into spatial feature maps.
4. **Pyramid construction** builds multi-scale dense features for decoder processing.
5. **Register-Gated Mamba blocks** decode the pyramid from coarse to fine scales while conditioning on DINOv3 register tokens.
6. **Task Adaptors** produce task-specific feature streams.
7. **Directed Cross-Task Mixing** exchanges selected semantic and geometric evidence while reducing negative transfer.
8. **Multi-Scale Convolutional Attention** refines dense predictions at multiple resolutions.
9. **Dense prediction heads** output semantic logits, metric depth, normals, and edge logits.

The paper reports decoder width 256, Mamba state size 32, four register tokens, and 64 depth bins. NYUDv2 uses all four heads. Cityscapes and ScanNet use only depth and semantics, the two outputs required by the spatial perception pipeline.

## Deployment Semantics

![M2H-MX in the Mono-Hydra++ mapping pipeline](../figures/mono_hydra_m2h_mx_pipeline.png)

The deployment-facing outputs are depth and semantics. These outputs are consumed by Mono-Hydra++ or another compatible mapping backend. The backend performs fusion, metric-semantic mapping, and downstream 3D scene graph construction.

M2H-MX should therefore be described as improving the dense evidence used by a mapping system, not as directly predicting a 3D scene graph.
