# CardioNet — ECG Arrhythmia Detection with Multi-Scale Temporal Attention

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![Dataset](https://img.shields.io/badge/Dataset-MIT--BIH-green)](https://physionet.org/content/mitdb/1.0.0/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A production-quality deep learning system for cardiac arrhythmia detection from single-lead ECG signals.
CardioNet combines **Multi-Scale Temporal Convolutional Networks** and **Transformer self-attention**
to classify heartbeats into five AAMI superclasses, addressing the severe class imbalance inherent
in the MIT-BIH Arrhythmia Database.

---

## Clinical Problem

Cardiac arrhythmias — abnormal heart rhythms — affect over 5 million Americans and are a leading
cause of sudden cardiac death. Manual ECG interpretation by cardiologists is expensive and
time-consuming at scale. Automated, interpretable arrhythmia detection enables:

- Real-time monitoring in wearable devices
- Pre-screening in resource-limited settings
- Decision support for clinical staff

---

## Model Architecture

```
Input ECG beat (1 × 360 samples, 1 second at 360 Hz)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│               Multi-Scale TCN                           │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │ Branch   │ │ Branch   │ │ Branch   │ │ Branch   │  │
│  │ dil=1   │ │ dil=2   │ │ dil=4   │ │ dil=8   │  │
│  │ RF=7 ms  │ │ RF=14 ms │ │ RF=28 ms │ │ RF=56 ms │  │
│  │ DilResBlk│ │ DilResBlk│ │ DilResBlk│ │ DilResBlk│  │
│  │    ×2    │ │    ×2    │ │    ×2    │ │    ×2    │  │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘  │
│       └────────────┴─────────────┴────────────┘         │
│                   Channel Concat + SE Attention          │
│                   1×1 Projection → (B, 512, 360)         │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│           Transformer Encoder (Pre-LN)                   │
│   Sinusoidal Positional Encoding                         │
│   Multi-Head Self-Attention (8 heads) × 2 layers         │
│   FFN: 512 → 1024 → 512,  GELU activation               │
└─────────────────────────────────────────────────────────┘
        │
        ▼
   AdaptiveAvgPool1d + AdaptiveMaxPool1d  (dual pooling)
        │
        ▼
   Classifier: Dropout → Linear(1024→256) → GELU → Linear(256→5)
        │
        ▼
   Class logits (B, 5)
```

### Key Components

| Component | Details |
|---|---|
| **DilatedResidualBlock** | Dilated conv × 2 + BatchNorm + GELU + SE attention + residual skip |
| **Squeeze-and-Excitation** | Channel-wise recalibration (Hu et al., CVPR 2018) |
| **Pre-LayerNorm Transformer** | More stable training than post-LN (Xiong et al., ICML 2020) |
| **Dual Pooling** | Avg-pool + Max-pool concatenation for richer global representation |
| **Label-Smoothing Focal Loss** | Focal weighting (Lin et al., ICCV 2017) + label smoothing for overconfidence |
| **Grad-CAM** | Temporal saliency maps for clinical interpretability |

---

## Expert Deep Learning Techniques

| Technique | Implementation | Purpose |
|---|---|---|
| Multi-scale dilated convolutions | Parallel branches, dilation ∈ {1, 2, 4, 8} | Capture arrhythmia patterns at multiple time scales |
| Squeeze-and-Excitation (SE) | Channel attention after each branch + after fusion | Adaptive feature recalibration |
| Pre-LayerNorm Transformer | `_PreNormTransformerLayer` | Global temporal dependencies, stable training |
| Mixed Precision Training | `torch.cuda.amp.autocast` + `GradScaler` | 2× memory efficiency, faster GPU training |
| Label-Smoothing Focal Loss | `LabelSmoothingFocalLoss` (γ=2, ε=0.1) | Combined class-imbalance + overconfidence regularization |
| Weighted Random Sampler | `WeightedRandomSampler` | Oversample rare arrhythmia classes |
| Cosine Annealing + Warm Restarts | `CosineAnnealingWarmRestarts` | Escape local minima, anneal into flatter minima |
| Gradient Clipping | `clip_grad_norm_` (max=1.0) | Prevent exploding gradients |
| Online ECG Augmentation | Amplitude scaling, Gaussian noise, time shift, baseline wander | Improve generalization |
| 1-D Grad-CAM | Backward hook on last TCN conv layer | Sample-level temporal saliency |
| Stratified K-fold splits | `train_test_split(..., stratify=y)` | Representative class distribution in all splits |
| Per-group AdamW | Separate weight decay for bias/norm vs. other params | Proper regularization |

---

## AAMI Arrhythmia Classes (EC57 Standard)

| Class | Symbol | Beats Included | Clinical Significance |
|---|---|---|---|
| **N** | Normal | N, L, R, e, j | Normal sinus rhythm |
| **S** | Supraventricular | A, a, J, S | Atrial ectopic beats |
| **V** | Ventricular | V, E | Ventricular ectopic — high risk |
| **F** | Fusion | F | Mixed ventricular-normal |
| **Q** | Unclassifiable | /, f, Q | Paced beats |

---

## Dataset

**MIT-BIH Arrhythmia Database** (PhysioNet, Moody & Mark 2001)
- 48 half-hour recordings from 47 subjects
- Sampled at 360 Hz, 11-bit resolution
- ~110,000 annotated beat labels
- Auto-downloaded via `wfdb` on first run

---

## Project Structure

```
ECG-Arrhythmia-Temporal-Attention/
├── configs/
│   └── default.yaml              # All hyperparameters
├── src/cardionet/
│   ├── data/
│   │   ├── preprocessing.py      # Beat extraction, AAMI mapping, normalization
│   │   └── dataset.py            # PyTorch Dataset, augmentation, DataLoaders
│   ├── models/
│   │   ├── blocks.py             # SEBlock1d, DilatedResidualBlock
│   │   ├── tcn.py                # MultiScaleTCN
│   │   ├── attention.py          # PositionalEncoding, Pre-LN TransformerEncoder
│   │   ├── cardionet.py          # Full CardioNet model
│   │   └── losses.py             # FocalLoss, LabelSmoothingFocalLoss
│   ├── training/
│   │   ├── trainer.py            # Training loop (AMP, grad clipping, scheduler)
│   │   ├── callbacks.py          # EarlyStopping, ModelCheckpoint
│   │   └── metrics.py            # F1, AUROC, per-class stats
│   └── evaluation/
│       ├── grad_cam.py           # 1-D Grad-CAM
│       └── evaluator.py          # Full eval pipeline + plots
├── scripts/
│   ├── download_data.py          # Standalone dataset download
│   ├── train.py                  # Training entry point
│   └── evaluate.py               # Checkpoint evaluation
├── requirements.txt
└── setup.cfg
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Pre-download the dataset
python scripts/download_data.py --data_dir ./data/mitbih

# 3. Train  (dataset auto-downloads on first run)
python scripts/train.py --config configs/default.yaml --device cuda

# 4. Evaluate a checkpoint with Grad-CAM
python scripts/evaluate.py \
    --checkpoint checkpoints/best_epoch042_macro_f10.9231.pt \
    --grad_cam
```

---

## Expected Results

| Metric | Expected |
|---|---|
| Accuracy | ≥ 98% |
| Macro F1 | ≥ 0.92 |
| Macro AUROC | ≥ 0.99 |
| V-class F1 | ≥ 0.95 |
| S-class F1 | ≥ 0.85 |

> Class N dominates the dataset (~83%). Per-class F1 for rare classes (S, F, Q)
> is the meaningful performance indicator, not overall accuracy.

---

## References

1. Lin, T.-Y. et al. "Focal Loss for Dense Object Detection." ICCV 2017.
2. Hu, J. et al. "Squeeze-and-Excitation Networks." CVPR 2018.
3. Vaswani, A. et al. "Attention Is All You Need." NeurIPS 2017.
4. Xiong, R. et al. "On Layer Normalization in the Transformer Architecture." ICML 2020.
5. Selvaraju, R. et al. "Grad-CAM: Visual Explanations from Deep Networks." ICCV 2017.
6. Moody, G. & Mark, R. "The impact of the MIT-BIH Arrhythmia Database." IEEE EMB Magazine, 2001.

---

## Author

**Mohammad Arifur Rahman**
M.S. Computer Science, Anderson University, SC  
[GitHub](https://github.com/razon1494) · [LinkedIn](https://linkedin.com/in/arifur-rahman123) · [Portfolio](https://arifur-rahman-profile.web.app)
