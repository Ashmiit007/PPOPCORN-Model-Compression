"""Shared utilities: numerically-safe sigmoid, training/eval loops, metrics.

These are the "Basic Functions" from the notebook, parameterised so they no
longer depend on module-level globals (``learning_rate``, ``device``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sigmoid(x: float) -> float:
    """Scalar sigmoid with underflow guard (verbatim from the notebook).

    For ``x <= -70`` the exponential underflows, so we clamp the result to 0.
    This is the squashing function that turns an importance score into a
    retention probability.
    """
    if x > -70:
        return 1 / (1 + math.exp(-x))
    return 0


def exp(weight: float) -> float:
    return math.exp(weight)


def train_model(model, train_loader, num_epochs, device, learning_rate=0.001,
                log_every=25):
    """Standard SGD training loop (lr, momentum=0.9, weight_decay=5e-4)."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4
    )
    model.train()
    for epoch in range(num_epochs):
        for i, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)

            labels_hat = model(imgs)
            n_corrects = (labels_hat.argmax(axis=1) == labels).sum().item()
            loss_value = criterion(labels_hat, labels)
            loss_value.backward()
            optimizer.step()
            optimizer.zero_grad()
            if (i + 1) % log_every == 0:
                acc = 100 * (n_corrects / labels.size(0))
                print(
                    f"epoch {epoch + 1}/{num_epochs}, "
                    f"step: {i + 1}/{len(train_loader)}: "
                    f"loss = {loss_value:.5f}, acc = {acc:.5f}%"
                )
        print()
    return model


@torch.no_grad()
def find_accuracy(test_loader, model, device) -> float:
    """Top-1 accuracy (%) over a loader. Restores train() mode on exit."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    model.train()
    return 100 * correct / total


def count_nonzero_params(model) -> int:
    """Number of non-zero parameters — the notebook's sparsity proxy."""
    return sum(torch.count_nonzero(p).item() for p in model.parameters())


def model_size_mb(model) -> float:
    """Approximate on-disk size in MB from parameter + buffer byte counts."""
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    n_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return n_bytes / (1024 ** 2)
