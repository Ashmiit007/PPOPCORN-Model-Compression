#!/usr/bin/env python3
"""Evaluate a saved checkpoint: top-1 accuracy, parameter count, and size.

Usage:
    python scripts/evaluate.py --config configs/vgg16_cifar10.yaml --checkpoint ./checkpoints/pruned_vgg16_cifar10.pth
"""

import _bootstrap  # noqa: F401
import argparse

from ppopcorn.config import load_config, get_device, set_seed
from ppopcorn.data import get_loaders
from ppopcorn.models import load_checkpoint
from ppopcorn.utils import find_accuracy, count_nonzero_params, model_size_mb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="Defaults to the config's pruned_checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    _, test_loader, _ = get_loaders(cfg)
    ckpt = args.checkpoint or cfg.pruned_checkpoint
    model = load_checkpoint(ckpt, device)

    acc = find_accuracy(test_loader, model, device)
    print(f"Checkpoint     : {ckpt}")
    print(f"Top-1 accuracy : {acc:.2f}%")
    print(f"Non-zero params: {count_nonzero_params(model):,}")
    print(f"Model size     : {model_size_mb(model):.1f} MB")


if __name__ == "__main__":
    main()
