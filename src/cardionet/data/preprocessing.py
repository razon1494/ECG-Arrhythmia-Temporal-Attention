"""
MIT-BIH ECG preprocessing: beat segmentation, normalization, AAMI class mapping.

Reference: ANSI/AAMI EC57:2012 standard for arrhythmia classification.
Beat classes are mapped to 5 superclasses as required by the standard.
"""

from __future__ import annotations

import numpy as np
import wfdb
from pathlib import Path
from typing import Tuple

# AAMI superclass mapping (EC57 standard)
AAMI_MAP = {
    # N – Normal / bundle-branch block beats
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    # S – Supraventricular ectopic
    "A": 1, "a": 1, "J": 1, "S": 1,
    # V – Ventricular ectopic
    "V": 2, "E": 2,
    # F – Fusion of ventricular and normal
    "F": 3,
    # Q – Unclassifiable / paced
    "/": 4, "f": 4, "Q": 4,
}

AAMI_LABELS = ["N (Normal)", "S (Supraventricular)", "V (Ventricular)", "F (Fusion)", "Q (Unclassifiable)"]

# Records recommended by AAMI EC57 (excludes pacemaker-dominated records)
TRAIN_RECORDS = [
    "100", "101", "103", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119",
    "121", "122", "123", "124", "200", "201", "202", "203", "205",
    "207", "208", "209", "210", "212", "213", "214", "215", "217",
    "219", "220", "221", "222", "223", "228", "230", "231", "232",
    "233", "234",
]


def preprocess_record(
    record_path: str,
    segment_length: int = 360,
    lead_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one MIT-BIH record, extract & label beat segments.

    Returns
    -------
    segments : np.ndarray, shape (N, 1, segment_length)
    labels   : np.ndarray, shape (N,), int in [0, 4]
    """
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, "atr")

    signal = record.p_signal[:, lead_index].astype(np.float32)
    signal = _normalize(signal)

    half = segment_length // 2
    segments, labels = [], []

    for sample_idx, symbol in zip(annotation.sample, annotation.symbol):
        if symbol not in AAMI_MAP:
            continue
        start = sample_idx - half
        end = sample_idx + half
        if start < 0 or end > len(signal):
            continue
        segments.append(signal[start:end])
        labels.append(AAMI_MAP[symbol])

    if not segments:
        return np.empty((0, 1, segment_length), dtype=np.float32), np.empty((0,), dtype=np.int64)

    segments = np.stack(segments)[:, np.newaxis, :]   # (N, 1, L)
    labels = np.array(labels, dtype=np.int64)
    return segments, labels


def extract_beats(
    data_dir: str | Path,
    record_ids: list[str],
    segment_length: int = 360,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract and concatenate beats from multiple records."""
    data_dir = Path(data_dir)
    all_segs, all_labels = [], []
    for rid in record_ids:
        path = str(data_dir / rid)
        segs, lbls = preprocess_record(path, segment_length)
        if len(segs):
            all_segs.append(segs)
            all_labels.append(lbls)

    segments = np.concatenate(all_segs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return segments, labels


def _normalize(signal: np.ndarray) -> np.ndarray:
    """Z-score normalization per signal segment."""
    mu, std = signal.mean(), signal.std()
    if std < 1e-8:
        return signal - mu
    return (signal - mu) / std


def compute_class_weights(labels: np.ndarray, num_classes: int = 5) -> np.ndarray:
    """Inverse-frequency class weights for loss balancing."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    weights = 1.0 / counts
    weights /= weights.sum()          # normalize to sum=1
    return weights * num_classes      # scale so mean weight ≈ 1
