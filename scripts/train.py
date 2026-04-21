"""
CardioNet training entry point.

Usage
-----
    # From project root:
    python scripts/train.py
    python scripts/train.py --config configs/default.yaml --device cuda
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cardionet.data import build_dataloaders
from cardionet.data.preprocessing import compute_class_weights, TRAIN_RECORDS, extract_beats
from cardionet.models import build_model
from cardionet.models.losses import build_criterion
from cardionet.training import Trainer
from cardionet.training.trainer import build_optimizer
from cardionet.evaluation import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train CardioNet")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--device", default=None, help="cuda | cpu | mps (auto-detect if omitted)")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Set global seeds for reproducibility
    seed = cfg["data"]["random_seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Data
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    # Pre-compute class weights on the full training split
    data_dir = Path(cfg["data"]["data_dir"])
    _, labels = extract_beats(data_dir, TRAIN_RECORDS, cfg["data"]["segment_length"])
    raw_weights = compute_class_weights(labels, cfg["model"]["num_classes"])
    class_weights = torch.tensor(raw_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.tolist()}")

    # Model
    model = build_model(cfg, device)

    # Optimizer & loss
    optimizer = build_optimizer(model, cfg)
    criterion = build_criterion(cfg, class_weights, device)

    # Train
    trainer = Trainer(model, criterion, optimizer, cfg, device)
    history = trainer.fit(train_loader, val_loader)

    # Load best checkpoint and evaluate on test set
    best_epoch = trainer.checkpoint.load_best(model, device)
    logger.info(f"Loaded best checkpoint from epoch {best_epoch}")

    evaluator = Evaluator(model, device, output_dir="./evaluation_outputs")
    test_metrics = evaluator.evaluate(test_loader, split="test")
    evaluator.plot_grad_cam(test_loader, num_samples=5)

    logger.info("Training complete.")
    return test_metrics


if __name__ == "__main__":
    main()
