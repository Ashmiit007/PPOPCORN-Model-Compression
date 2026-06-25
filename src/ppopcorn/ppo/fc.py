"""Structured pruning of fully-connected neurons with PPO (notebook cells 29-32).

Mirrors :mod:`conv` but operates on ``model.classifier`` neurons. Two details
are preserved verbatim from the notebook because they affect the learned
scores: the per-iteration gradient is divided by ``num_batches`` (not the batch
count), and the default score learning rate is ``0.1``.
"""

from __future__ import annotations

import copy
import random

import torch

from .core import update_delta_w, update_w, calculate_advantage
from ..utils import sigmoid


def zero_out_neuron(model, layer_index, neuron_index):
    """Soft-prune a single FC neuron by zeroing its row of weights and bias."""
    layer = model.classifier[layer_index]
    if isinstance(layer, torch.nn.Linear):
        with torch.no_grad():
            layer.weight.data[neuron_index] = 0
            if layer.bias is not None:
                layer.bias.data[neuron_index] = 0
    else:
        print(f"Layer at index {layer_index} is not a fully connected layer.")


def ppo_drop_fc(model, layer_ind, neuron_ind, neuron_weight):
    """Bernoulli drop decision for one neuron (1 = dropped, 0 = kept)."""
    if random.uniform(0, 1) >= sigmoid(neuron_weight):
        zero_out_neuron(model, layer_ind, neuron_ind)
        return 1
    return 0


def drop_neurons(model, weights, layer_index):
    """Apply Bernoulli drops to every neuron; return the action matrix."""
    neurons_dropped = [[] for _ in range(len(weights))]
    for layer_ind, layer in enumerate(weights):
        for neuron_ind, neuron_weight in enumerate(layer):
            neurons_dropped[layer_ind].append(
                ppo_drop_fc(model, layer_index[layer_ind], neuron_ind, neuron_weight)
            )
    return neurons_dropped


def calculate_reward_fc(model, images, labels, device, lambd=-200):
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


def calculate_layer_reward_fc(neurons_dropped, reward):
    """Per-layer reward scaled by the number of neurons dropped in that layer."""
    layer_reward = [0] * len(neurons_dropped)
    for i in range(len(layer_reward)):
        layer_reward[i] = reward * sum(neurons_dropped[i])
    return layer_reward


def ppo_iter_fc(model, weights, test_loader, layer_ind, device, iter_cnt,
                total_layer_reward_per_iteration, prev_weights,
                lambd=-200, eps=0.2, lr=0.1):
    """One PPO iteration over the FC layers (gradient averaged by num_batches)."""
    delta_w = [[0] * len(layer) for layer in weights]
    total_reward = 0
    cnt = 0

    for _, (images, labels) in enumerate(test_loader):
        model_test = copy.deepcopy(model)
        model_test.eval()
        neurons_dropped = drop_neurons(model_test, weights, layer_ind)
        reward = calculate_reward_fc(model_test, images, labels, device, lambd)
        total_reward += reward
        layer_reward = calculate_layer_reward_fc(neurons_dropped, reward)
        cnt += 1
        for ind in range(len(layer_reward)):
            total_layer_reward_per_iteration[ind] += layer_reward[ind]
        advantage = calculate_advantage(
            layer_reward, total_layer_reward_per_iteration, iter_cnt + 1 + cnt
        )
        delta_w = update_delta_w(
            delta_w, layer_reward, neurons_dropped, weights, prev_weights,
            advantage, eps,
        )

    total_samples = len(test_loader.dataset)
    batch_size = test_loader.batch_size
    num_batches = (total_samples + batch_size - 1) // batch_size
    for i in range(len(delta_w)):
        for j in range(len(delta_w[i])):
            delta_w[i][j] /= num_batches

    weights = update_w(delta_w, weights, lr)
    print(f"Total Reward: {total_reward}")
    return weights


def ppo_fc(model, weights, test_loader, num_iters, layer_ind, prev_weights,
           device, lambd=-200, eps=0.2, lr=0.1, verbose=True):
    """Run ``num_iters`` PPO iterations over the fully-connected layers."""
    total_layer_reward_per_iteration = [0] * len(weights)
    total_samples = len(test_loader.dataset)
    batch_size = test_loader.batch_size
    num_batches = (total_samples + batch_size - 1) // batch_size
    for i in range(num_iters):
        weights = ppo_iter_fc(
            model, weights, test_loader, layer_ind, device, i * num_batches,
            total_layer_reward_per_iteration, prev_weights, lambd, eps, lr,
        )
        if verbose:
            print(weights)
    return weights
