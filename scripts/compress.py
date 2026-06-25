#!/usr/bin/env python3
"""Compress a model using the learned importance scores, fine-tune, and evaluate.

Two modes:
  --mode slider  (default): soft-prune to user-defined conv/FC compression rates
                            (proportional to negative-score share), then fine-tune.
                            Use --conv-pct / --fc-pct to override the config rates.
  --mode remove           : physically remove all negative-score units (shrinks
                            the model on disk), then fine-tune.

Usage:
    python scripts/compress.py --config configs/vgg16_cifar10.yaml
    python scripts/compress.py --config configs/vgg16_cifar10.yaml --conv-pct 50 --fc-pct 80
    python scripts/compress.py --config configs/vgg16_cifar10.yaml --mode remove
"""

import _bootstrap  # noqa: F401
import argparse
import os

import torch

from ppopcorn.config import load_config, get_device, set_seed
from ppopcorn.data import get_loaders
from ppopcorn.models import load_checkpoint, save_checkpoint
from ppopcorn.importance import init_conv_scores, init_fc_scores
from ppopcorn.slider import prune_complete_model
from ppopcorn.prune import drop_channels_final, drop_neurons_final
from ppopcorn.utils import (
    train_model, find_accuracy, count_nonzero_params, model_size_mb,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["slider", "remove"], default="slider")
    parser.add_argument("--conv-pct", type=float, default=None)
    parser.add_argument("--fc-pct", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"[INFO] device={device}  mode={args.mode}")

    train_loader, test_loader, _ = get_loaders(cfg)
    model = load_checkpoint(cfg.base_checkpoint, device)

    weights_conv = torch.load(cfg.conv_scores_path, weights_only=False)
    weights_fc = torch.load(cfg.fc_scores_path, weights_only=False)
    _, index_lis_conv = init_conv_scores(model, cfg.conv_init_score)
    _, index_lis_fc = init_fc_scores(model, cfg.fc_init_score)

    base_acc = find_accuracy(test_loader, model, device)
    print(f"[INFO] base accuracy = {base_acc:.2f}%  size = {model_size_mb(model):.1f} MB")

    if args.mode == "slider":
        conv_pct = args.conv_pct if args.conv_pct is not None else cfg.conv_compression
        fc_pct = args.fc_pct if args.fc_pct is not None else cfg.fc_compression
        model_new, acc, nz = prune_complete_model(
            model, train_loader, test_loader, conv_pct, fc_pct,
            weights_conv, index_lis_conv, weights_fc, index_lis_fc,
            device, num_epochs=cfg.finetune_epochs, learning_rate=cfg.base_lr,
        )
        print(f"[RESULT] slider conv={conv_pct}% fc={fc_pct}% -> "
              f"acc={acc:.2f}%  nonzero_params={nz}")
    else:  # remove
        drop_channels_final(model, weights_conv, index_lis_conv)
        drop_neurons_final(model, weights_fc, index_lis_fc)
        model = model.to(device)
        print(f"[INFO] after removal: {count_nonzero_params(model)} nonzero params, "
              f"{model_size_mb(model):.1f} MB")
        train_model(model, train_loader, cfg.finetune_epochs, device, cfg.base_lr)
        acc = find_accuracy(test_loader, model, device)
        model_new = model
        print(f"[RESULT] remove-negatives -> acc={acc:.2f}%  "
              f"size={model_size_mb(model_new):.1f} MB")

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    save_checkpoint(model_new, cfg.pruned_checkpoint)
    print(f"[OK] Saved pruned model -> {cfg.pruned_checkpoint}")


if __name__ == "__main__":
    main()
