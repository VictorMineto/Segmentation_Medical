# Attention U-Net — a controlled ablation study

**3D multi-organ segmentation of abdominal MRI · Deep learning · Medical imaging · Model interpretability**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/) [![Dataset](https://img.shields.io/badge/Dataset-CHAOS-177E89)](#dataset-and-methodology)

**Authors:** Victor Mineto and Julie Maurel

Do attention gates improve 3D medical image segmentation enough to justify their computational cost? This study compares 3D U-Net and Attention U-Net under controlled training conditions, investigates alternative losses and sampling strategies, and examines attention maps and segmentation failures.

<p align="center">
  <img src="figures/archive_figure3_test_01_19_compact.png" alt="Liver segmentation for two distinct held-out test patients, comparing U-Net, Attention U-Net and gate 4" width="900">
</p>

*Held-out test cases 01 and 19, baseline models. Each row is a different patient. Green: ground truth; red: predicted liver contour; right: gate 4 attention map (cyan: reference contour).*

[Technical report (French, PDF)](docs/report_Mineto_Maurel.pdf) · [Ablation notebook](notebooks/etude_ablation.ipynb) · [Data exploration](notebooks/EDA.ipynb) · [Reported macro scores](results/reported_scores.csv)

## Architecture

<p align="center">
  <img src="figures/attention_unet_architecture.svg" alt="3D Attention U-Net with four encoder and decoder levels, three gated skip connections and a common bottleneck-derived gating signal" width="900">
</p>

Both networks use a 3D encoder–decoder with four skip connections. In **Attention U-Net**, gates 2–4 filter the encoder features before decoder concatenation; the highest-resolution skip (level 1) remains unchanged. In this implementation, all three gates receive a common contextual signal $g$ computed from the bottleneck.

### How an attention gate works

$$
\alpha_i=\operatorname{Upsample}\left(\sigma\left(\psi_i\left(\operatorname{ReLU}(\theta_i(x_i)+\operatorname{Resize}(\phi_i(g)))\right)\right)\right)
$$

- $x_i$: encoder features; $g$: coarse contextual features. Learned 3D convolutions project both tensors to a compatible feature space.
- $\alpha_i\in[0,1]$: spatial attention coefficients, obtained with a sigmoid and resized to the encoder resolution.
- The gate multiplies $x_i$ by $\alpha_i$, applies a $1\times1\times1$ convolution and batch normalization, then passes the filtered features to the decoder.

Unlike a standard skip connection, this mechanism can suppress irrelevant spatial responses while retaining useful anatomical detail. Attention coefficients are **not organ probabilities**.

[Network implementation](Attention-Gated-Networks/models/networks/unet_grid_attention_3D.py) · [Attention gate implementation](Attention-Gated-Networks/models/layers/grid_attention_layer.py)

## Dataset and methodology

CHAOS abdominal T2-SPIR MRI: 20 annotated patient volumes, split into 14 training, 3 validation and 3 held-out test volumes. The target classes are liver, spleen, right kidney, left kidney and background.

Both architectures were trained for 271 epochs with SGD, using 3D patches of `160 × 160 × 32`. Checkpoints were selected using validation Dice; test evaluation used full volumes excluding padding.

| Experiment | Training strategy |
|---|---|
| A — Baseline | Cross-entropy, random crops |
| B | Soft Dice loss, random crops |
| C — Targeted crops | Cross-entropy, 70% organ-centered crops / 30% random crops |
| D | Targeted crops + random gamma contrast |

## Results — held-out test set

**Dice coefficient per organ** (three held-out patients; higher is better). The best reported score in each row is bold.

| Organ | U-Net · A | Attention U-Net · A | U-Net · C | Attention U-Net · C |
|---|---:|---:|---:|---:|
| Liver | 0.8874 | 0.9025 | 0.8921 | **0.9063** |
| Spleen | **0.8243** | 0.8199 | 0.7393 | 0.7964 |
| Right kidney | 0.9106 | 0.8912 | 0.8938 | **0.9152** |
| Left kidney | 0.7926 | 0.7933 | 0.7815 | **0.8128** |
| **Macro Dice** | 0.8537 | 0.8517 | 0.8267 | **0.8577** |

*Source: Table 1 of the [technical report](docs/report_Mineto_Maurel.pdf). Macro Dice averages the four foreground organs; background is excluded. Only experiments A and C were evaluated on the historical test set.*

| Computational cost | U-Net 3D | Attention U-Net 3D |
|---|---:|---:|
| Parameters (reported) | 1,965,349 | 2,221,832 |
| Median forward latency (NVIDIA L4, FP32) | 137.81 ms | 148.31 ms |

Under the same baseline protocol, attention does not improve macro Dice (0.8517 vs 0.8537). With targeted crops, Attention U-Net reaches the highest observed test score (0.8577). The latter comparison changes the sampling strategy as well as the architecture when compared with U-Net A, so it does not isolate the effect of attention. The small test set precludes a claim of statistical superiority.

## Validation ablation

| Experiment | U-Net 3D | Attention U-Net 3D |
|---|---:|---:|
| A — Baseline | **0.5572** | 0.5470 |
| B — Dice loss | 0.5272 | 0.5331 |
| C — Targeted crops | 0.5234 | **0.5680** |
| D — Crops + gamma | **0.5517** | 0.5484 |

## Qualitative analysis

<p align="center">
  <img src="figures/03_cas_difficiles_segmentation.png" alt="Difficult validation cases showing reference contours and predictions for spleen, liver and left kidney" width="780">
</p>

*Difficult validation examples: ground truth and predictions from both architectures. Non-zero attention activations do not guarantee accurate segmentation.*

[Attention maps and feature analysis](notebooks/etude_ablation.ipynb) · [Cross-validation normalization comparison](figures/21_dice_macro_cv_comparaison_normalisations.png)

## Repository

- `Attention-Gated-Networks/`: network implementation and training utilities.
- `notebooks/`: exploratory data analysis and ablation experiments.
- `figures/`, `results/`, `docs/`: archived visualizations, macro Dice scores and technical report.
- `demo_ablation_interactive.py`: optional Streamlit dashboard.

Re-running the historical training requires the original MRI dataset, exact patient splits, configurations and checkpoints/logs where applicable. These results are from an academic study, not a clinically validated system.

## References

- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas*, arXiv:1804.03999, 2018.
- Kavur et al., *CHAOS Challenge — combined (CT-MR) healthy abdominal organ segmentation*, Medical Image Analysis, 2021.

The original upstream implementation and dataset remain subject to their own terms.
