"""PyTorch Dataset and DataLoader construction for MIT-BIH."""

from __future__ import annotations

import numpy as np
import wfdb
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from .preprocessing import (
    extract_beats, compute_class_weights, TRAIN_RECORDS,
)


def download_mitbih(data_dir: str | Path) -> None:
    """Download MIT-BIH Arrhythmia Database from PhysioNet."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MIT-BIH to {data_dir} ...")
    wfdb.dl_database("mitdb", str(data_dir))
    print("Download complete.")


class MITBIHDataset(Dataset):
    """Beat-level ECG dataset with optional online augmentation."""

    def __init__(
        self,
        segments: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.segments = torch.from_numpy(segments)   # (N, 1, L) float32
        self.labels = torch.from_numpy(labels)       # (N,) int64
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.segments[idx].clone()
        y = self.labels[idx]
        if self.augment:
            x = self._augment(x)
        return x, y

    # ------------------------------------------------------------------
    # Online augmentation (time-domain, signal-preserving)
    # ------------------------------------------------------------------
    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """Apply random amplitude scaling, Gaussian noise, and time shift."""
        # Amplitude scaling ±20 %
        if torch.rand(1) < 0.5:
            x = x * (0.8 + 0.4 * torch.rand(1))

        # Additive Gaussian noise (SNR ≥ 20 dB)
        if torch.rand(1) < 0.5:
            noise_std = x.std() * 0.05
            x = x + torch.randn_like(x) * noise_std

        # Random time shift ≤ 10 samples (circular)
        if torch.rand(1) < 0.3:
            shift = torch.randint(-10, 11, (1,)).item()
            x = torch.roll(x, shift, dims=-1)

        # Baseline wander (low-freq sinusoid)
        if torch.rand(1) < 0.3:
            L = x.shape[-1]
            t = torch.linspace(0, 2 * torch.pi, L)
            freq = torch.rand(1) * 0.5   # 0–0.5 cycles per window
            wander = 0.05 * x.std() * torch.sin(2 * torch.pi * freq * t)
            x = x + wander.unsqueeze(0)

        return x


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train / val / test DataLoaders with stratified splits."""
    data_dir = Path(cfg["data"]["data_dir"])

    if not data_dir.exists() or not any(data_dir.iterdir()):
        download_mitbih(data_dir)

    segments, labels = extract_beats(
        data_dir,
        TRAIN_RECORDS,
        segment_length=cfg["data"]["segment_length"],
    )

    seed = cfg["data"]["random_seed"]
    test_size = cfg["data"]["test_size"]
    val_size = cfg["data"]["val_size"]

    idx = np.arange(len(labels))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=test_size, stratify=labels, random_state=seed
    )
    relative_val = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=relative_val,
        stratify=labels[idx_trainval],
        random_state=seed,
    )

    train_ds = MITBIHDataset(segments[idx_train], labels[idx_train], augment=True)
    val_ds = MITBIHDataset(segments[idx_val], labels[idx_val], augment=False)
    test_ds = MITBIHDataset(segments[idx_test], labels[idx_test], augment=False)

    # Oversample minority classes in training
    class_weights = compute_class_weights(labels[idx_train])
    sample_weights = torch.tensor(
        [class_weights[y] for y in labels[idx_train]], dtype=torch.float32
    )
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    bs = cfg["training"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    pin = cfg["data"].get("pin_memory", True)

    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=nw, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=nw, pin_memory=pin)

    print(f"Dataset  |  train: {len(train_ds):,}  val: {len(val_ds):,}  test: {len(test_ds):,}")
    return train_loader, val_loader, test_loader
