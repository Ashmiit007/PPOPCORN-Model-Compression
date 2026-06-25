"""Dataset and dataloader construction for CIFAR-10 and Intel Images.

Both datasets are resized to 227x227 (AlexNet/VGG16 input) and normalised with
the CIFAR-10 statistics used throughout the paper's experiments. The optional
*subclass* path reproduces the notebook's class-subset experiment.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torchvision
from torchvision import transforms

# Normalisation constants used for every experiment in the notebook.
_MEAN = (0.4914, 0.4822, 0.4465)
_STD = (0.2023, 0.1994, 0.2010)


def build_transform(image_size: int = 227) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


def _build_datasets(cfg) -> Tuple[object, object, List[str]]:
    transform = build_transform(cfg.image_size)
    if cfg.dataset == "cifar10":
        trainset = torchvision.datasets.CIFAR10(
            root=cfg.data_root, train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.CIFAR10(
            root=cfg.data_root, train=False, download=True, transform=transform
        )
        classes = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ]
    elif cfg.dataset == "intel":
        trainset = torchvision.datasets.ImageFolder(
            root=cfg.intel_train_dir, transform=transform
        )
        testset = torchvision.datasets.ImageFolder(
            root=cfg.intel_test_dir, transform=transform
        )
        classes = trainset.classes
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset!r}")
    return trainset, testset, classes


def _targets(dataset) -> List[int]:
    """Return per-sample integer labels for CIFAR10 or ImageFolder."""
    if hasattr(dataset, "targets"):
        return list(dataset.targets)
    return [label for _, label in dataset.samples]


def get_loaders(cfg) -> Tuple[torch.utils.data.DataLoader,
                              torch.utils.data.DataLoader, List[str]]:
    """Build (train_loader, test_loader, classes) from a :class:`Config`.

    When ``cfg.subclass`` is set, only the classes in ``cfg.classes_to_keep``
    are retained (the notebook's subclass experiment).
    """
    trainset, testset, classes = _build_datasets(cfg)

    if cfg.subclass and cfg.classes_to_keep:
        class_to_idx = {c: i for i, c in enumerate(classes)}
        target_labels = [class_to_idx[c] for c in cfg.classes_to_keep]
        train_idx = [i for i, t in enumerate(_targets(trainset)) if t in target_labels]
        test_idx = [i for i, t in enumerate(_targets(testset)) if t in target_labels]
        trainset = torch.utils.data.Subset(trainset, train_idx)
        testset = torch.utils.data.Subset(testset, test_idx)

    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers,
    )
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
    )
    return train_loader, test_loader, classes
