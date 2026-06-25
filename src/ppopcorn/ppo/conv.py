"""Structured pruning of convolutional filters with PPO (notebook cells 25-28).

The agent samples a Bernoulli drop decision per filter from its retention
probability ``sigmoid(score)``, evaluates the resulting accuracy-aware reward on
a batch, and uses it to update the importance scores. Filters are zeroed (soft
pruning) during exploration; physical removal happens later in :mod:`prune`.
"""

from __future__ import annotations

import copy
import random

import torch

from .core import update_delta_w, update_w, calculate_advantage
from ..utils import sigmoid


def zero_out_channel(model, layer_index, channel_index):
    """Soft-prune a single conv filter by zeroing its weights and bias."""
    layer = model.features[layer_index]
    if isinstance(layer, torch.nn.Conv2d):
        with torch.no_grad():
            layer.weight[channel_index, :, :, :] = 0
            if layer.bias is not None:
                layer.bias[channel_index] = 0
    else:
        print(f"Layer at index {layer_index} is not a Conv2d layer.")


def ppo_drop_conv(model, layer_ind, channel_ind, channel_weight):
    """Bernoulli drop decision for one filter (1 = dropped, 0 = kept)."""
    if random.uniform(0, 1) >= sigmoid(channel_weight):
        zero_out_channel(model, layer_ind, channel_ind)
        return 1
    return 0


def drop_channels(model, weights, layer_index):
    """Apply Bernoulli drops to every filter; return the action matrix."""
    channels_dropped = [[] for _ in range(len(weights))]
    for layer_ind, layer in enumerate(weights):
        for channel_ind, channel_weight in enumerate(layer):
            channels_dropped[layer_ind].append(
                ppo_drop_conv(model, layer_index[layer_ind], channel_ind, channel_weight)
            )
    return channels_dropped


def calculate_reward_conv(model, images, labels, device, lambd=-200):
    """Accuracy-aware reward (paper Eq. 4): correct - kappa * incorrect."""
    images = images.to(device)
    labels = labels.to(device)
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)
    total = labels.size(0)
    correct = (predicted == labels).sum().item()
    reward = correct + ((total - correct) * lambd)
    reward /= total
    return reward


def calculate_layer_reward_conv(channels_dropped, reward):
    """Per-layer reward scaled by the number of units dropped in that layer."""
    layer_reward = [0] * len(channels_dropped)
    for i in range(len(layer_reward)):
        layer_reward[i] = reward * sum(channels_dropped[i])
    return layer_reward


def ppo_iter_conv(model, weights, test_loader, layer_ind, device,
                  total_layer_reward_per_iteration, iter_cnt, prev_weights,
                  lambd=-200, eps=0.2, lr=0.01):
    """One PPO iteration over the conv layers (averaged across all batches)."""
    delta_w = [[0] * len(layer) for layer in weights]
    total_reward = 0
    cnt = 0

    for _, (images, labels) in enumerate(test_loader):
        model_test = copy.deepcopy(model)
        model_test.eval()
        channels_dropped = drop_channels(model_test, weights, layer_ind)
        reward = calculate_reward_conv(model_test, images, labels, device, lambd)
        total_reward += reward
        layer_reward = calculate_layer_reward_conv(channels_dropped, reward)
        for ind in range(len(layer_reward)):
            total_layer_reward_per_iteration[ind] += layer_reward[ind]
        cnt += 1
        advantage = calculate_advantage(
            layer_reward, total_layer_reward_per_iteration, iter_cnt + cnt
        )
        delta_w = update_delta_w(
            delta_w, layer_reward, channels_dropped, weights, prev_weights,
            advantage, eps,
        )

    for i in range(len(delta_w)):
        for j in range(len(delta_w[i])):
            delta_w[i][j] /= cnt
    weights = update_w(delta_w, weights, lr)
    print(f"Total Reward: {total_reward}")
    return weights


def ppo_conv(model, weights, test_loader, num_iters, layer_ind, prev_weights,
             device, lambd=-200, eps=0.2, lr=0.01, verbose=True):
    """Run ``num_iters`` PPO iterations over the convolutional layers.

    Returns the learned importance scores (nested per-layer lists). Units whose
    score has gone negative are the ones the slider/pruner will remove first.
    """
    total_samples = len(test_loader.dataset)
    batch_size = test_loader.batch_size
    num_batches = (total_samples + batch_size - 1)
    total_layer_reward_per_iteration = [0] * len(weights)
    for i in range(num_iters):
        weights = ppo_iter_conv(
            model, weights, test_loader, layer_ind, device,
            total_layer_reward_per_iteration, i * num_batches, prev_weights,
            lambd, eps, lr,
        )
        if verbose:
            print(weights)
            print(total_layer_reward_per_iteration)
    return weights
