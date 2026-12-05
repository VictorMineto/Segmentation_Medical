# Attention U-Net: a controlled ablation study

**3D multi-organ segmentation of abdominal MRI | Deep learning · Medical imaging · Model interpretability**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/) [![Dataset](https://img.shields.io/badge/Dataset-CHAOS-177E89)](#dataset-and-methodology)

**Authors:** Victor Mineto and Julie Maurel

Do attention gates improve 3D medical image segmentation enough to justify their additional computational cost? This project compares U-Net and Attention U-Net under controlled training conditions, investigates alternative losses and sampling strategies, and examines attention maps and segmentation failures.

![Liver segmentation and attention gates on a validation case](figures/attention_patient_03_foie.jpg)

*Representative validation case from the original experiments. Green: reference contour; red: predicted contour; heatmaps: attention coefficients (not organ probabilities).*

[Technical report (French, PDF)](docs/report_Mineto_Maurel.pdf) · [Ablation notebook](notebooks/etude_ablation.ipynb) · [Exploratory data analysis](notebooks/EDA.ipynb) · [Reported scores (CSV)](results/reported_scores.csv)

## Key findings

|  | U-Net 3D | Attention U-Net 3D |
| --- | ---: | ---: |
| Baseline test Dice (macro) | **0.8537** | 0.8517 |
| Organ-centered crops test Dice | 0.8267 | **0.8577** |
| Trainable/model parameter count as reported | 1,965,349 | 2,221,832 |
| Median forward latency (NVIDIA L4, FP32) | 137.81 ms | 148.31 ms |

Attention gates increased the parameter count by **13.05%**, median forward latency by approximately **7.6%**, and peak GPU memory by **6.4%**, without a consistent segmentation improvement at an identical training protocol. The highest observed test Dice (0.8577) belongs to Attention U-Net with targeted crops; this does not isolate the effect of attention from the sampling strategy.

## Dataset and methodology

The study uses **20 annotated abdominal T2-SPIR MRI volumes** from the CHAOS challenge, split at patient level into 14 training, 3 validation and 3 held-out test volumes. The four target organs are the liver, spleen and left/right kidneys (background excluded from macro Dice).

- Volumes padded to `320 × 320 × 40`; training patches of `160 × 160 × 32`.
- Common training budget: 271 epochs, SGD (initial learning rate 0.003, momentum 0.9).
- Checkpoint selected by validation Dice, never by test performance.
- Evaluation on full volumes, excluding padding; Dice, IoU, precision, sensitivity and HD95 in millimetres.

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

Conceptual comparison of the two skip-connection paths (not a layer-by-layer diagram). The attention variant uses three learnable gates to modulate encoder features with contextual information.

### Controlled ablations

| Experiment | Modification |
| --- | --- |
| A | Cross-entropy, original random crops (baseline) |
| B | Soft Dice loss instead of cross-entropy |
| C | Cross-entropy; 70% organ-centered crops, 30% random crops |
| D | C plus random gamma contrast augmentation |
| E0 / E1 | Five-fold patient-level cross-validation, original vs robust normalization (clipping, median/IQR) |

## Results

### Validation — three patients

| Experiment | U-Net 3D | Attention U-Net 3D |
| --- | ---: | ---: |
| A — baseline | **0.5572** | 0.5470 |
| B — Dice loss | 0.5272 | 0.5331 |
| C — targeted crops | 0.5234 | **0.5680** |
| D — crops + gamma | 0.5517 | 0.5484 |

![Training and validation cross entropy](figures/01_loss_cross_entropy_train_validation.png)

Training and validation loss diverge, suggesting limited generalization in this small dataset.

### Held-out test — three patients

| Organ | U-Net A | Attention A | U-Net C | Attention C |
| --- | ---: | ---: | ---: | ---: |
| Liver | 0.8874 | 0.9025 | 0.8921 | 0.9063 |
| Spleen | 0.8243 | 0.8199 | 0.7393 | 0.7964 |
| Right kidney | 0.9106 | 0.8912 | 0.8938 | 0.9152 |
| Left kidney | 0.7926 | 0.7933 | 0.7815 | 0.8128 |
| **Macro Dice** | **0.8537** | **0.8517** | **0.8267** | **0.8577** |

![Comparison of test metrics](figures/11_metriques_test_comparaison.png)

Only A and C were evaluated on the historical test set. In particular, the baseline comparison controls the training strategy, whereas comparing Attention C with U-Net A changes both architecture and crop sampling.

## Model interpretability and failure analysis

<table>
<tr><td width="50%"><b>Successful liver segmentation</b><br><img src="figures/attention_patient_03_foie.jpg" alt="Successful case"></td><td width="50%"><b>Failure despite attention activation</b><br><img src="figures/attention_patient_15_foie.jpg" alt="Difficult case"></td></tr>
</table>

Attention maps are not segmentation probabilities: non-zero activations do not guarantee accurate organ predictions. Encoder/decoder feature maps and the effect of attention gates are also inspected.

![Feature maps before and after attention gate 3](figures/avant_apres_gate3_patient_15.jpg)

### Cross-validation extension

The notebook implements five external folds over the 17 development patients with internal checkpoint selection, comparing original and robust intensity normalization (20 model/fold/normalization combinations). The supplied archive contains a cross-validation figure but not its underlying CSVs or evaluation manifests. The figure is preserved for qualitative review; exact aggregate scores and completion status are not independently verified here.

[View the archived cross-validation plot](figures/21_dice_macro_cv_comparaison_normalisations.png).

## Repository structure

```text
.
├── README.md
├── notebooks/
│   ├── EDA.ipynb
│   └── etude_ablation.ipynb
├── figures/                         # Archived experiment visualizations
├── results/
│   └── reported_scores.csv          # Transcribed historical macro Dice values
├── docs/
│   └── report_Mineto_Maurel.pdf
├── demo_ablation_interactive.py     # Optional read-only Streamlit dashboard
├── requirements.txt
└── .gitignore
```

## Usage and reproduction

### Browse the results without data or a GPU

The report, figures, CSV and notebook Markdown are available directly on GitHub. To open the optional local demo:

```bash
python -m pip install -r requirements.txt
python -m streamlit run demo_ablation_interactive.py --server.address localhost
```

The demo contains static historical score summaries. Training curves require the original experiment logs, and the volume explorer requires the original `demo_data/` NPZ exports. Neither is included. The app does not train a model or run inference.

### Re-run experiments (requires additional files)

This is a research-artifact repository, not a standalone training distribution. The original implementation, MRI data, split manifest, original configs and trained checkpoints were not included in the submitted archive. Retrieve the exact original versions from the experiment environment, rather than assuming a fresh upstream clone reproduces the modified pipeline. Place them beside `notebooks/`:

```text
Attention-UNet-Ablation/
├── Attention-Gated-Networks/         # Original implementation, incl. train_segmentation.py
├── MR-dataset-split/
│   ├── splits.json
│   ├── train/{image,label}/
│   ├── validation/{image,label}/
│   └── test/{image,label}/
├── experiences_originales/          # Original configs, logs and checkpoints
│   └── essai_300_epochs/             # Baseline (required by the ablation notebook)
└── notebooks/
```

Install PyTorch appropriate for the CUDA runtime, plus the original implementation's dependencies. `requirements.txt` lists direct analysis/demo dependencies only; the precise training environment was not provided. Start Jupyter from the repository root, open `EDA.ipynb` or `etude_ablation.ipynb`, and follow the notebook's section-by-section guide. Do not use Run All before preparing external assets. Training, patch installation and historical test evaluation are disabled by default; enable only the intended action.

## Limitations

The validation and historical test sets contain only three patients each. The marked variation across cases and lack of repeated random seeds do not establish statistical superiority of either architecture. The study is an academic experiment, not a validated clinical system. Cross-validation and external dataset evaluation should be interpreted separately from the historical test results.

## References and attribution

- Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas*, arXiv:1804.03999, 2018.
- Kavur et al., *CHAOS Challenge — combined (CT-MR) healthy abdominal organ segmentation*, Medical Image Analysis 69:101950, 2021.

The original report and notebooks are credited to Victor Mineto and Julie Maurel. The original upstream implementation and dataset remain subject to their own terms. No project license has been assigned pending agreement between the authors; check dataset and institutional terms before public redistribution of derived MRI figures and other materials.
