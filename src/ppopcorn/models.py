"""Model builders and checkpoint I/O for VGG16 and AlexNet.

The original notebook only ever *loaded* pre-trained ``.pth`` files (via
``torch.load``) and never showed how the base networks were constructed. We add
explicit builders so ``scripts/train_base.py`` can produce base checkpoints from
scratch, adapted to the dataset's ``num_classes``.

Both architectures expose ``.features`` (the convolutional stack) and
``.classifier`` (the dense stack); the entire PPOPCORN pipeline indexes into
these two ``nn.Sequential`` containers, exactly as the notebook does.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Construct a VGG16 or AlexNet with a classification head of ``num_classes``.

    ``pretrained=True`` initialises from ImageNet weights (useful as a warm
    start before training the base model on CIFAR-10 / Intel Images).
    """
    name = name.lower()
    weights = "DEFAULT" if pretrained else None
    if name == "vgg16":
        model = models.vgg16(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
    elif name == "alexnet":
        model = models.alexnet(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {name!r} (expected 'vgg16' or 'alexnet')")
    return model


def save_checkpoint(model: nn.Module, path: str) -> None:
    """Save the *whole* model object (matches the notebook's torch.save usage)."""
    torch.save(model, path)


def load_checkpoint(path: str, device=None) -> nn.Module:
    """Load a model saved with :func:`save_checkpoint`."""
    model = torch.load(path, map_location=device, weights_only=False)
    if device is not None:
        model = model.to(device)
    return model
