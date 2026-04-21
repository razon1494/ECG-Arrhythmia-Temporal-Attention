"""Full evaluation pipeline: metrics, confusion matrix, Grad-CAM plots."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from ..models.cardionet import CardioNet
from ..training.metrics import AAMI_LABELS, collect_outputs, compute_metrics, format_metrics
from .grad_cam import GradCAM1D

logger = logging.getLogger(__name__)


class Evaluator:
    """Comprehensive evaluation: metrics, confusion matrix, Grad-CAM."""

    def __init__(
        self,
        model: CardioNet,
        device: torch.device,
        output_dir: str = "./evaluation_outputs",
    ) -> None:
        self.model = model
        self.device = device
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def evaluate(self, loader: DataLoader, split: str = "test") -> dict:
        """Run full evaluation on a DataLoader. Returns metric dict."""
        logits, targets = collect_outputs(self.model, loader, self.device)
        metrics = compute_metrics(logits, targets)

        logger.info(f"\n{'='*50}\n{split.upper()} SET RESULTS\n{format_metrics(metrics)}\n{'='*50}")

        preds = logits.argmax(axis=1)
        report = classification_report(targets, preds, target_names=AAMI_LABELS, zero_division=0)
        logger.info(f"\nClassification Report:\n{report}")

        self._plot_confusion_matrix(targets, preds, split)
        return metrics

    # ------------------------------------------------------------------
    def plot_grad_cam(
        self,
        loader: DataLoader,
        num_samples: int = 5,
        class_idx: int | None = None,
    ) -> None:
        """Plot Grad-CAM saliency overlaid on ECG beats and save to disk."""
        target_layer = self.model.tcn.project[0]
        cam_engine = GradCAM1D(self.model, target_layer)

        self.model.eval()
        samples_collected = 0
        fig, axes = plt.subplots(num_samples, 1, figsize=(14, 3 * num_samples))
        if num_samples == 1:
            axes = [axes]

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.device)
            heatmaps = cam_engine(x_batch, class_idx)   # (B, L)
            logits = self.model(x_batch).argmax(dim=1).cpu().numpy()

            for i in range(len(x_batch)):
                if samples_collected >= num_samples:
                    break

                signal = x_batch[i, 0].cpu().detach().numpy()   # (L,)
                heat = heatmaps[i]                               # (L,)
                true_cls = y_batch[i].item()
                pred_cls = logits[i]

                ax = axes[samples_collected]
                t = np.arange(len(signal))

                # Plot signal coloured by saliency
                for j in range(len(t) - 1):
                    ax.fill_between([t[j], t[j + 1]], signal[j], signal[j + 1],
                                    color=plt.cm.hot(heat[j]), alpha=0.4)
                ax.plot(t, signal, "k-", linewidth=0.8)
                ax.set_title(
                    f"True: {AAMI_LABELS[true_cls]}   Pred: {AAMI_LABELS[pred_cls]}",
                    fontsize=11,
                )
                ax.set_xlabel("Sample index")
                ax.set_ylabel("Amplitude (norm.)")
                ax.spines[["top", "right"]].set_visible(False)

                samples_collected += 1

            if samples_collected >= num_samples:
                break

        cam_engine.remove_hooks()

        plt.suptitle("Grad-CAM Saliency on ECG Beats (red = high importance)", fontsize=13, y=1.01)
        plt.tight_layout()
        save_path = self.out / "grad_cam.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Grad-CAM saved → {save_path}")

    # ------------------------------------------------------------------
    def _plot_confusion_matrix(self, targets: np.ndarray, preds: np.ndarray, split: str) -> None:
        cm = confusion_matrix(targets, preds, labels=list(range(5)))
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, data, fmt, title in zip(
            axes,
            [cm, cm_pct],
            ["d", ".2%"],
            ["Counts", "Row-normalized (%)"],
        ):
            sns.heatmap(
                data, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=AAMI_LABELS, yticklabels=AAMI_LABELS,
                ax=ax, linewidths=0.5,
            )
            ax.set_title(f"Confusion Matrix — {title}", fontsize=12)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")

        plt.suptitle(f"CardioNet Evaluation — {split.capitalize()} Set", fontsize=13)
        plt.tight_layout()
        path = self.out / f"confusion_matrix_{split}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Confusion matrix saved → {path}")
