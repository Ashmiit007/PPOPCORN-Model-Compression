"""Physical model shrinking (notebook cells 46-51).

Unlike the slider (which zeroes units), these routines *remove* units from the
network and rewire the adjacent layers, actually reducing the parameter count
and on-disk size. They prune every unit whose learned importance score is
negative, and can be run independently of the slider, directly after the PPO
iterations. A short fine-tune afterwards recovers accuracy.

Note: removal targets units with negative scores only — to hit a specific
compression rate, use the slider in :mod:`slider` instead.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def drop_final_channels_layer(model, channels_to_remove, layer_idx, next_layer_idx):
    """Remove conv filters from ``layer_idx`` and fix the next conv's in-channels."""
    prev_layer = model.features[layer_idx]
    if isinstance(prev_layer, torch.nn.Conv2d):
        channels_to_remove = sorted(channels_to_remove, reverse=True)
        keep_channels = [
            i for i in range(prev_layer.out_channels) if i not in channels_to_remove
        ]

        # Shrink output channels of this layer.
        prev_layer.weight = nn.Parameter(prev_layer.weight[keep_channels, :, :, :])
        if prev_layer.bias is not None:
            prev_layer.bias = nn.Parameter(prev_layer.bias[keep_channels])

        # Shrink input channels of the next conv layer to match.
        next_layer = model.features[next_layer_idx]
        if isinstance(next_layer, torch.nn.Conv2d):
            next_layer.weight = nn.Parameter(next_layer.weight[:, keep_channels, :, :])


def drop_channels_final(model, weights, layer_index):
    """Physically remove conv filters with negative scores; return action matrix."""
    channels_dropped = [[] for _ in range(len(weights))]
    for layer_ind, layer in enumerate(weights):
        channels_to_drop = []
        for channel_ind, channel_weight in enumerate(layer):
            if channel_weight < 0:
                channels_to_drop.append(channel_ind)
                channels_dropped[layer_ind].append(1)
            else:
                channels_dropped[layer_ind].append(0)
        # The last conv layer has no following conv to rewire, so it is skipped.
        if layer_ind < len(weights) - 1:
            drop_final_channels_layer(
                model, channels_to_drop,
                layer_index[layer_ind], layer_index[layer_ind + 1],
            )
    return channels_dropped


def remove_neurons(model, layer_index, neurons_to_drop):
    """Remove neurons from a Linear layer and rewire the next Linear layer.

    Args:
        model: model exposing a ``classifier`` (``nn.Sequential``).
        layer_index: index of the target Linear layer in ``classifier``.
        neurons_to_drop: indices of neurons to drop from the target layer.

    Returns:
        The updated model.
    """
    classifier = model.classifier
    target_layer = classifier[layer_index]
    if not isinstance(target_layer, nn.Linear):
        raise TypeError(f"Layer at index {layer_index} is not an nn.Linear layer.")

    # Mask of neurons to keep.
    mask = torch.ones(target_layer.out_features, dtype=torch.bool)
    mask[neurons_to_drop] = False

    # Rebuild the target layer with fewer outputs.
    new_out_features = target_layer.out_features - len(neurons_to_drop)
    new_target_layer = nn.Linear(target_layer.in_features, new_out_features)
    new_target_layer.weight.data = target_layer.weight.data[mask].clone()
    new_target_layer.bias.data = target_layer.bias.data[mask].clone()
    classifier[layer_index] = new_target_layer

    # Rewire the next Linear layer's inputs to the surviving neurons.
    next_linear_index = None
    for i in range(layer_index + 1, len(classifier)):
        if isinstance(classifier[i], nn.Linear):
            next_linear_index = i
            break

    if next_linear_index is not None:
        next_layer = classifier[next_linear_index]
        new_next_layer = nn.Linear(new_target_layer.out_features, next_layer.out_features)
        new_next_layer.weight.data = next_layer.weight.data[:, mask].clone()
        new_next_layer.bias.data = next_layer.bias.data.clone()
        classifier[next_linear_index] = new_next_layer

    return model


def drop_neurons_final(model, weights, layer_index):
    """Physically remove FC neurons with negative scores; return action matrix."""
    neurons_dropped = [[] for _ in range(len(weights))]
    for layer_ind, layer in enumerate(weights):
        indexes = []
        for neuron_ind, neuron_weight in enumerate(layer):
            if neuron_weight < 0:
                indexes.append(neuron_ind)
                neurons_dropped[layer_ind].append(1)
            else:
                neurons_dropped[layer_ind].append(0)
        indexes.reverse()
        model = remove_neurons(model, layer_index[layer_ind], indexes)
    return neurons_dropped
