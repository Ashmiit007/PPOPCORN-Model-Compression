#!/usr/bin/env python3
"""Download / prepare datasets.

CIFAR-10 is fetched automatically by torchvision. The Intel Image
Classification dataset is hosted on Kaggle and must be downloaded manually (it
requires Kaggle authentication); this script prints the exact steps and the
directory layout the configs expect.

Usage:
    python scripts/download_data.py --config configs/vgg16_cifar10.yaml
"""

import _bootstrap  # noqa: F401
import argparse

from ppopcorn.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if cfg.dataset == "cifar10":
        import torchvision
        print(f"[INFO] Downloading CIFAR-10 into {cfg.data_root} ...")
        torchvision.datasets.CIFAR10(root=cfg.data_root, train=True, download=True)
        torchvision.datasets.CIFAR10(root=cfg.data_root, train=False, download=True)
        print("[OK] CIFAR-10 ready.")
    elif cfg.dataset == "intel":
        print(
            "[INFO] Intel Image Classification must be downloaded from Kaggle:\n"
            "  https://www.kaggle.com/datasets/puneet6060/intel-image-classification\n\n"
            "Option A (Kaggle CLI):\n"
            "  pip install kaggle\n"
            "  kaggle datasets download -d puneet6060/intel-image-classification \\\n"
            f"      -p {cfg.data_root} --unzip\n\n"
            "Expected layout after unzip:\n"
            f"  {cfg.intel_train_dir}\n"
            f"  {cfg.intel_test_dir}\n"
        )
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset!r}")


if __name__ == "__main__":
    main()
