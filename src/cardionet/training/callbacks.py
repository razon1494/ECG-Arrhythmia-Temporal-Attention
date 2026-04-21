"""Training callbacks: EarlyStopping and ModelCheckpoint."""

from __future__ import annotations

import logging
import torch
from pathlib import Path

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Parameters
    ----------
    patience  : epochs to wait after last improvement before stopping
    min_delta : minimum change to qualify as improvement
    mode      : 'min' (lower is better) or 'max' (higher is better)
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-4, mode: str = "max") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.counter = 0
        self.triggered = False

    def __call__(self, value: float) -> bool:
        improved = (
            value < self.best - self.min_delta
            if self.mode == "min"
            else value > self.best + self.min_delta
        )
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


class ModelCheckpoint:
    """Save the best model checkpoint based on a monitored metric.

    Parameters
    ----------
    checkpoint_dir : directory to save .pt files
    monitor        : metric name used for comparison
    mode           : 'min' or 'max'
    """

    def __init__(self, checkpoint_dir: str, monitor: str = "macro_f1", mode: str = "max") -> None:
        self.ckpt_dir = Path(checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.best_path: Path | None = None

    def __call__(self, model: torch.nn.Module, metrics: dict, epoch: int) -> bool:
        """Save if improved. Returns True when a new best is saved."""
        value = metrics.get(self.monitor, 0.0)
        improved = (
            value < self.best if self.mode == "min" else value > self.best
        )
        if improved:
            self.best = value
            path = self.ckpt_dir / f"best_epoch{epoch:03d}_{self.monitor}{value:.4f}.pt"
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "metrics": metrics}, path)
            if self.best_path and self.best_path.exists():
                self.best_path.unlink()   # remove previous best
            self.best_path = path
            logger.info(f"  ✓ Saved checkpoint → {path.name}")
            return True
        return False

    def load_best(self, model: torch.nn.Module, device: torch.device) -> int:
        """Load best checkpoint into model. Returns epoch number."""
        if self.best_path is None or not self.best_path.exists():
            raise FileNotFoundError("No checkpoint saved yet.")
        ckpt = torch.load(self.best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        return ckpt["epoch"]
