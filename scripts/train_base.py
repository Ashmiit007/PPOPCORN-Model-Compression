#!/usr/bin/env python3
"""Train a base (uncompressed) VGG16 / AlexNet and save the checkpoint.

Usage:
    python scripts/train_base.py --config configs/vgg16_cifar10.yaml
    python scripts/train_base.py --config configs/vgg16_cifar10.yaml --pretrained
"""

import _bootstrap  # noqa: F401
import argparse
import os

from ppopcorn.config import load_config, get_device, set_seed
from ppopcorn.data import get_loaders
from ppopcorn.models import build_model, save_checkpoint
from ppopcorn.utils import train_model, find_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pretrained", action="store_true",
                        help="Warm-start from ImageNet weights")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override base_epochs from the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"[INFO] device={device}")

    train_loader, test_loader, classes = get_loaders(cfg)
    print(f"[INFO] classes={classes}")

    model = build_model(cfg.model, cfg.num_classes, pretrained=args.pretrained).to(device)
    epochs = args.epochs if args.epochs is not None else cfg.base_epochs
    train_model(model, train_loader, epochs, device, cfg.base_lr)

    acc = find_accuracy(test_loader, model, device)
    print(f"[RESULT] Base {cfg.model} on {cfg.dataset}: accuracy = {acc:.2f}%")

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    save_checkpoint(model, cfg.base_checkpoint)
    print(f"[OK] Saved base model -> {cfg.base_checkpoint}")


if __name__ == "__main__":
    main()
