# Attention U-Net: a controlled ablation study

**3D multi-organ segmentation of abdominal MRI. Deep learning / Medical imaging / Model interpretability**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/) [![Dataset](https://img.shields.io/badge/Dataset-CHAOS-177E89)](#dataset-and-methodology)

**Authors:** Victor Mineto and Julie Maurel

Do attention gates improve 3D medical image segmentation enough to justify their additional computational cost? This project compares U-Net and Attention U-Net under controlled training conditions, investigates alternative losses and sampling strategies, and examines attention maps and segmentation failures.

![Liver segmentation and attention gates on a validation case](figures/attention_patient_03_foie.jpg)

*Representative validation case from the original experiments. Green: reference contour; red: predicted contour; heatmaps: attention coefficients (not organ probabilities).*

[Technical report (French, PDF)](docs/report_Mineto_Maurel.pdf)

|  | U-Net 3D | Attention U-Net 3D |
| --- | ---: | ---: |
| Baseline test Dice (macro) | **0.8537** | 0.8517 |
| Organ-centered crops test Dice | 0.8267 | **0.8577** |
| Trainable/model parameter count as reported | 1,965,349 | 2,221,832 |
| Median forward latency (NVIDIA L4, FP32) | 137.81 ms | 148.31 ms |

### Architecture

```mermaid
flowchart LR
    X[3D MRI] --> E[Encoder]
    E --> B[Bottleneck]
    B --> D[Decoder]
    D --> Y[5-class segmentation]
    E -->|U-Net: direct skip| D
    E -->|Attention U-Net: gated skip| G[Attention gate]
    B -. context .-> G
    G --> D
```
