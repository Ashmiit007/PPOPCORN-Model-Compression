#!/usr/bin/env python3
"""Run PPO-based structured pruning and save the learned importance scores.

Loads the base checkpoint, initialises per-unit importance scores, runs the PPO
iterations over the convolutional and fully-connected layers, and saves the
resulting score vectors so the compression step can reuse them without re-running
the (expensive) RL loop.

Usage:
    python scripts/run_ppo.py --config configs/vgg16_cifar10.yaml
"""

import _bootstrap  # noqa: F401
import argparse
import os

import torch

from ppopcorn.config import load_config, get_device, set_seed
from ppopcorn.data import get_loaders
from ppopcorn.models import load_checkpoint
from ppopcorn.importance import init_conv_scores, init_fc_scores
from ppopcorn.ppo.conv import ppo_conv
from ppopcorn.ppo.fc import ppo_fc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--iters", type=int, default=None,
                        help="Override ppo_iters from the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"[INFO] device={device}")

    _, test_loader, _ = get_loaders(cfg)
    model = load_checkpoint(cfg.base_checkpoint, device)
    iters = args.iters if args.iters is not None else cfg.ppo_iters

    # --- Convolutional layers ---
    conv_scores, index_lis_conv = init_conv_scores(model, cfg.conv_init_score)
    print(f"[INFO] conv layers: {len(conv_scores)} (indices {index_lis_conv})")
    weights_conv = ppo_conv(
        model, conv_scores, test_loader, iters, index_lis_conv,
        prev_weights=conv_scores, device=device,
        lambd=cfg.reward_lambda, eps=cfg.clip_eps, lr=cfg.conv_lr,
    )

    # --- Fully-connected layers ---
    fc_scores, index_lis_fc = init_fc_scores(model, cfg.fc_init_score)
    print(f"[INFO] fc layers: {len(fc_scores)} (indices {index_lis_fc})")
    weights_fc = ppo_fc(
        model, fc_scores, test_loader, iters, index_lis_fc,
        prev_weights=fc_scores, device=device,
        lambd=cfg.reward_lambda, eps=cfg.clip_eps, lr=cfg.fc_lr,
    )

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.save(weights_conv, cfg.conv_scores_path)
    torch.save(weights_fc, cfg.fc_scores_path)
    print(f"[OK] Saved conv scores -> {cfg.conv_scores_path}")
    print(f"[OK] Saved fc scores   -> {cfg.fc_scores_path}")


if __name__ == "__main__":
    main()
