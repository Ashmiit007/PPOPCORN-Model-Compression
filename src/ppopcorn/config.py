"""Configuration loading and reproducibility helpers.

A single YAML file fully describes an experiment (model, dataset, paths, and
all PPO / pruning hyperparameters). This replaces the hard-coded globals and
absolute paths that the original notebook relied on.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np
import torch
import yaml


@dataclass
class Config:
    """Experiment configuration. Mirrors the knobs exposed in the notebook."""

    # --- identity ---
    model: str = "vgg16"                 # "vgg16" | "alexnet"
    dataset: str = "cifar10"             # "cifar10" | "intel"
    num_classes: int = 10
    image_size: int = 227

    # --- data ---
    data_root: str = "./data"
    intel_train_dir: str = "./data/intel-image-classification/seg_train/seg_train"
    intel_test_dir: str = "./data/intel-image-classification/seg_test/seg_test"
    batch_size: int = 128
    num_workers: int = 2
    # Optional subclass experiment: keep only a subset of classes (paper §3).
    subclass: bool = False
    classes_to_keep: Optional[List[str]] = None

    # --- checkpoints ---
    checkpoint_dir: str = "./checkpoints"
    base_checkpoint: str = "./checkpoints/base_vgg16_cifar10.pth"
    conv_scores_path: str = "./checkpoints/weights_conv.pth"
    fc_scores_path: str = "./checkpoints/weights_fc.pth"
    pruned_checkpoint: str = "./checkpoints/pruned.pth"

    # --- base-model training ---
    base_epochs: int = 40
    base_lr: float = 0.001

    # --- PPO structured pruning (defaults match the paper / notebook) ---
    conv_init_score: float = 2.0         # init importance for conv filters
    fc_init_score: float = 3.9           # init importance for FC neurons
    ppo_iters: int = 25                  # number of PPO iterations per layer group
    reward_lambda: float = -200.0        # penalty (kappa) for misclassification
    clip_eps: float = 0.2                # PPO clipping range epsilon
    conv_lr: float = 0.01                # score learning rate (conv)
    fc_lr: float = 0.1                   # score learning rate (fc)

    # --- compression slider ---
    conv_compression: float = 40.0       # % of conv units to prune
    fc_compression: float = 80.0         # % of fc units to prune
    finetune_epochs: int = 12

    # --- runtime ---
    seed: int = 42
    device: str = "auto"                 # "auto" | "cuda" | "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str) -> Config:
    """Load a YAML file into a :class:`Config`, ignoring unknown keys gracefully."""
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    known = {f.name for f in Config.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
    return Config(**raw)


def get_device(pref: str = "auto") -> torch.device:
    """Resolve the compute device. 'auto' picks CUDA when available."""
    if pref == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
