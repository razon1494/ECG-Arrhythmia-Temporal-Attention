"""Evaluation metrics: macro F1, per-class F1, sensitivity, specificity, AUROC."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score,
)
from typing import Dict


AAMI_LABELS = ["N", "S", "V", "F", "Q"]


def compute_metrics(
    all_logits: np.ndarray,
    all_targets: np.ndarray,
    num_classes: int = 5,
) -> Dict[str, float]:
    """Compute a comprehensive set of metrics from raw logits and targets.

    Returns
    -------
    dict with keys:
        accuracy, macro_f1, weighted_f1,
        per_class_f1_{N,S,V,F,Q},
        macro_auroc (one-vs-rest)
    """
    preds = np.argmax(all_logits, axis=1)
    probs = _softmax(all_logits)

    acc = float((preds == all_targets).mean())
    macro_f1 = f1_score(all_targets, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_targets, preds, average="weighted", zero_division=0)
    per_class_f1 = f1_score(all_targets, preds, average=None, zero_division=0)

    # AUROC (macro, one-vs-rest; requires at least 2 classes present)
    try:
        present = np.unique(all_targets)
        if len(present) >= 2:
            macro_auroc = roc_auc_score(
                all_targets, probs, multi_class="ovr", average="macro",
                labels=np.arange(num_classes),
            )
        else:
            macro_auroc = float("nan")
    except ValueError:
        macro_auroc = float("nan")

    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_auroc": macro_auroc,
    }
    for i, name in enumerate(AAMI_LABELS):
        metrics[f"f1_{name}"] = float(per_class_f1[i]) if i < len(per_class_f1) else 0.0

    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    lines = [
        f"  Accuracy      : {metrics['accuracy']:.4f}",
        f"  Macro F1      : {metrics['macro_f1']:.4f}",
        f"  Weighted F1   : {metrics['weighted_f1']:.4f}",
        f"  Macro AUROC   : {metrics['macro_auroc']:.4f}",
        "  Per-class F1  :",
    ]
    for name in AAMI_LABELS:
        lines.append(f"    {name} : {metrics.get('f1_' + name, 0):.4f}")
    return "\n".join(lines)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@torch.no_grad()
def collect_outputs(model, loader, device):
    """Run model over a DataLoader and return (logits, targets) as numpy arrays."""
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.cpu().numpy())
        all_targets.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_targets)
