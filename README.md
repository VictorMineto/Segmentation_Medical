# Attention U-Net — a controlled ablation study
[Technical report (French, PDF)](docs/report_Mineto_Maurel.pdf)

**3D multi-organ segmentation of abdominal MRI · Deep learning · Medical imaging · Model interpretability**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/) [![Dataset](https://img.shields.io/badge/Dataset-CHAOS-177E89)](#dataset-and-methodology)

**Authors:** Victor Mineto and Julie Maurel

Do attention gates improve 3D medical image segmentation enough to justify their computational cost ? This study compares 3D U-Net and Attention U-Net under controlled training conditions, investigates alternative losses and sampling strategies, and examines attention maps and segmentation failures.

<p align="center">
  <img src="figures/archive_figure3_test_01_19_compact.png" alt="Liver segmentation for two distinct held-out test patients, comparing U-Net, Attention U-Net and gate 4" width="900">
</p>

*Each row is a different patient. Green: ground truth. Red: predicted liver contour. Right: gate 4 attention map (cyan: reference contour)*

## Architecture

<p align="center">
  <img src="figures/attention_unet_architecture.svg" alt="3D Attention U-Net with four encoder and decoder levels, three gated skip connections and a common bottleneck-derived gating signal" width="900">
</p>

Both networks use a 3D encoder–decoder with four skip connections. In **Attention U-Net**, gates 2–4 filter the encoder features before decoder concatenation. The highest-resolution skip (level 1) remains unchanged. In this implementation, all three gates receive a common contextual signal $g$ computed from the bottleneck.

### How an attention gate works

$$
\alpha_i=\mathrm{Upsample}\left(\sigma\left(\psi_i\left(\mathrm{ReLU}(\theta_i(x_i)+\mathrm{Resize}(\phi_i(g)))\right)\right)\right)
$$

- $x_i$: encoder features; $g$: coarse contextual features. Learned 3D convolutions project both tensors to a compatible feature space.
- $\alpha_i\in[0,1]$: spatial attention coefficients, obtained with a sigmoid and resized to the encoder resolution.
- The gate multiplies $x_i$ by $\alpha_i$, applies a $1\times1\times1$ convolution and batch normalization, then passes the filtered features to the decoder.

Unlike a standard skip connection, this mechanism can suppress irrelevant spatial responses while retaining useful anatomical detail.

[Network implementation](Attention-Gated-Networks/models/networks/unet_grid_attention_3D.py) · [Attention gate implementation](Attention-Gated-Networks/models/layers/grid_attention_layer.py)

## Dataset and methodology

CHAOS abdominal T2-SPIR MRI: 20 annotated patient volumes, split into 14 training, 3 validation and 3 held-out test volumes. The target classes are liver, spleen, right kidney, left kidney and background.

| Experiment | Training strategy |
|---|---|
| A — Baseline | Cross-entropy, random crops |
| B | Soft Dice loss, random crops |
| C — Targeted crops | Cross-entropy, 70% organ-centered crops / 30% random crops |
| D | Targeted crops + random gamma contrast |

## Results on test set :

**Dice coefficient per organ** (three held-out patients; higher is better). The best reported score in each row is bold.

| Organ | U-Net : A | Attention U-Net : A | U-Net : C | Attention U-Net : C |
|---|---:|---:|---:|---:|
| Liver | 0.8874 | 0.9025 | 0.8921 | **0.9063** |
| Spleen | **0.8243** | 0.8199 | 0.7393 | 0.7964 |
| Right kidney | 0.9106 | 0.8912 | 0.8938 | **0.9152** |
| Left kidney | 0.7926 | 0.7933 | 0.7815 | **0.8128** |
| **Macro Dice** | 0.8537 | 0.8517 | 0.8267 | **0.8577** |


| Computational cost | U-Net 3D | Attention U-Net 3D |
|---|---:|---:|
| Parameters | 1,965,349 | 2,221,832 |
| Median forward latency (NVIDIA L4, FP32) | 137.81 ms | 148.31 ms |



## References

- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas*, arXiv:1804.03999, 2018.
- Kavur et al., *CHAOS Challenge — combined (CT-MR) healthy abdominal organ segmentation*, Medical Image Analysis, 2021.
