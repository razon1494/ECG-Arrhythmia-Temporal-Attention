"""
Training loop with:
  - Mixed-precision (torch.cuda.amp)
  - Gradient clipping
  - Cosine annealing with warm restarts (CosineAnnealingWarmRestarts)
  - EarlyStopping + ModelCheckpoint callbacks
  - Per-epoch logging to console
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from .callbacks import EarlyStopping, ModelCheckpoint
from .metrics import compute_metrics, format_metrics, collect_outputs

logger = logging.getLogger(__name__)


class Trainer:
    """Manages the full training lifecycle.

    Parameters
    ----------
    model      : CardioNet instance
    criterion  : LabelSmoothingFocalLoss (or any nn.Module loss)
    optimizer  : AdamW recommended
    cfg        : full config dict
    device     : torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg: dict,
        device: torch.device,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = device

        t_cfg = cfg["training"]
        s_cfg = cfg["scheduler"]
        cb_cfg = cfg["callbacks"]

        self.max_epochs = t_cfg["epochs"]
        self.grad_clip = t_cfg["grad_clip"]
        self.use_amp = t_cfg["mixed_precision"] and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        self.scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=s_cfg["T_0"],
            T_mult=s_cfg["T_mult"],
            eta_min=s_cfg["eta_min"],
        )

        self.early_stop = EarlyStopping(patience=cb_cfg["early_stopping_patience"], mode="max")
        self.checkpoint = ModelCheckpoint(cb_cfg["checkpoint_dir"], monitor="macro_f1", mode="max")

        self.history: list[dict] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> list[dict]:
        """Train until max_epochs or early stopping."""
        logger.info(f"Training on {self.device}  |  AMP: {self.use_amp}")

        for epoch in range(1, self.max_epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(train_loader)
            val_metrics = self._eval_epoch(val_loader)
            val_metrics["train_loss"] = train_loss
            val_metrics["epoch"] = epoch
            val_metrics["lr"] = self.optimizer.param_groups[0]["lr"]

            self.history.append(val_metrics)
            self.checkpoint(self.model, val_metrics, epoch)

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:03d}/{self.max_epochs}  "
                f"loss={train_loss:.4f}  "
                f"macro_f1={val_metrics['macro_f1']:.4f}  "
                f"acc={val_metrics['accuracy']:.4f}  "
                f"lr={val_metrics['lr']:.2e}  "
                f"({elapsed:.1f}s)"
            )

            if self.early_stop(val_metrics["macro_f1"]):
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

        return self.history

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item() * x.size(0)

        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> dict:
        self.model.eval()
        all_logits, all_targets = [], []

        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            with autocast(enabled=self.use_amp):
                logits = self.model(x)
            all_logits.append(logits.cpu().float().numpy())
            all_targets.append(y.numpy())

        logits_np = np.concatenate(all_logits)
        targets_np = np.concatenate(all_targets)
        return compute_metrics(logits_np, targets_np, self.cfg["model"]["num_classes"])


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW with weight decay, excluding bias and norm params."""
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "bn" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    t = cfg["training"]
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": t["weight_decay"]},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=t["learning_rate"],
    )
