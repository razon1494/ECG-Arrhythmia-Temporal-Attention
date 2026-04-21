"""
Run evaluation on a saved checkpoint.

Usage
-----
    python scripts/evaluate.py --checkpoint checkpoints/best_epoch042_macro_f10.9231.pt
    python scripts/evaluate.py --checkpoint checkpoints/best.pt --grad_cam
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cardionet.data import build_dataloaders
from cardionet.models import build_model
from cardionet.evaluation import Evaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a saved CardioNet checkpoint")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--grad_cam", action="store_true", help="Also generate Grad-CAM plots")
    p.add_argument("--num_cam_samples", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Device: {device}")

    _, _, test_loader = build_dataloaders(cfg)
    model = build_model(cfg, device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    logger.info(f"Loaded checkpoint: {args.checkpoint}  (epoch {ckpt.get('epoch', '?')})")

    evaluator = Evaluator(model, device)
    evaluator.evaluate(test_loader, split="test")

    if args.grad_cam:
        evaluator.plot_grad_cam(test_loader, num_samples=args.num_cam_samples)


if __name__ == "__main__":
    main()
