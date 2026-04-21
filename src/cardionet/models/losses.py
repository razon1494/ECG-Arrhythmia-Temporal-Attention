"""
Loss functions for handling severe class imbalance in ECG arrhythmia data.

MIT-BIH label distribution (approx.):
  N ~83%  |  S ~3%  |  V ~7%  |  F ~0.7%  |  Q ~0.8%

  FocalLoss             – down-weights easy negatives (Lin et al., ICCV 2017)
  LabelSmoothingFocalLoss – focal loss + label smoothing for overconfidence
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss with per-class alpha weighting.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Parameters
    ----------
    alpha   : per-class weights, shape (num_classes,). None → uniform.
    gamma   : focusing parameter. 0 = cross-entropy. Recommended: 2.0.
    reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, C) raw model outputs
        targets : (B,)   ground-truth class indices
        """
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()

        log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - p_t) ** self.gamma
        loss = -focal_weight * log_p_t

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LabelSmoothingFocalLoss(nn.Module):
    """Focal loss with label smoothing.

    Replaces the hard one-hot target with a smoothed distribution:
        y_smooth = (1 - eps) * y_hard + eps / C

    This regularizes overconfident predictions while retaining focal weighting
    to focus on hard misclassified examples.

    Parameters
    ----------
    num_classes   : C
    alpha         : per-class weights (same semantics as FocalLoss)
    gamma         : focal parameter
    label_smoothing: eps in [0, 1). Typical: 0.1.
    reduction     : 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        num_classes: int,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.1,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.eps = label_smoothing
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, C = logits.shape

        # Smoothed soft targets
        with torch.no_grad():
            soft_targets = torch.full((B, C), self.eps / C, device=logits.device)
            soft_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.eps + self.eps / C)

        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()

        # Focal weight based on probability of the true class
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - p_t) ** self.gamma

        # Cross-entropy with soft targets
        ce = -(soft_targets * log_p).sum(dim=1)
        loss = focal_weight * ce

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def build_criterion(cfg: dict, class_weights: torch.Tensor | None, device: torch.device) -> nn.Module:
    """Instantiate the loss function from config."""
    alpha = class_weights.to(device) if class_weights is not None else None
    return LabelSmoothingFocalLoss(
        num_classes=cfg["model"]["num_classes"],
        alpha=alpha,
        gamma=cfg["training"]["focal_gamma"],
        label_smoothing=cfg["training"]["label_smoothing"],
    )
