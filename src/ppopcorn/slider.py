"""Compression slider — user-defined compression rates (notebook cells 39-42).

Given the importance scores learned by PPO, the slider prunes a user-specified
*percentage* of units, distributing the cut across layers in proportion to each
layer's share of **negative** scores (paper §3.4, Algorithm 1). This is the
soft/zeroing version used to sweep accuracy-vs-compression trade-offs; physical
shrinking lives in :mod:`prune`.

``type=0`` prunes convolutional filters, ``type=1`` prunes FC neurons.
"""

from __future__ import annotations

import copy
import math

from .ppo.conv import zero_out_channel
from .ppo.fc import zero_out_neuron
from .utils import find_accuracy, train_model, count_nonzero_params


def prune_agents_ratio_negatives(model, weights_agents, index_lis,
                                 percent_to_prune, type):
    """Zero out ``percent_to_prune`` % of units, allocated by negative-score share.

    Within each layer the lowest-scoring units are pruned first. Returns a deep
    copy of ``model`` with the selected units zeroed.
    """
    pruned_model = copy.deepcopy(model)

    # Step 1: total units and how many to prune overall.
    total_agents = sum(len(layer) for layer in weights_agents)
    total_to_prune = math.ceil((percent_to_prune / 100) * total_agents)

    # Step 2: count negative scores per layer.
    neg_counts = [sum(1 for w in layer if w < 0) for layer in weights_agents]
    total_negatives = sum(neg_counts)

    if total_negatives == 0:
        print("[WARN] No negative weights found. Skipping pruning.")
        return pruned_model

    # Step 3: per-layer prune budget proportional to negative-score share.
    prune_plan = []
    for layer_weights, neg_count in zip(weights_agents, neg_counts):
        ratio = neg_count / total_negatives
        planned = math.ceil(ratio * total_to_prune)
        planned = min(planned, len(layer_weights))  # cap at layer width
        prune_plan.append(planned)

    print(f"[INFO] Pruning plan per layer: {prune_plan} "
          f"(Total: {sum(prune_plan)} units)")

    # Step 4: in each layer, prune the lowest-scoring units.
    for layer_idx, num_prune in enumerate(prune_plan):
        if num_prune == 0:
            continue
        layer_weights = weights_agents[layer_idx]
        indexed_weights = sorted(enumerate(layer_weights), key=lambda x: x[1])
        agents_to_prune = [idx for idx, _ in indexed_weights[:num_prune]]

        actual_layer_index = index_lis[layer_idx]
        for agent_idx in agents_to_prune:
            if type == 0:
                zero_out_channel(pruned_model, actual_layer_index, agent_idx)
            else:
                zero_out_neuron(pruned_model, actual_layer_index, agent_idx)

    return pruned_model


def prune_layer_pct(pct, model, weights, index_lis, type, device):
    """Convenience wrapper: prune ``pct`` % of one unit type, move to device."""
    print(f"\n==== Pruning {pct}% of units based on ratio of negative weights ====")
    pruned_model = prune_agents_ratio_negatives(
        model=model, weights_agents=weights, index_lis=index_lis,
        percent_to_prune=pct, type=type,
    )
    return pruned_model.to(device)


def prune_complete_model(model, train_loader, test_loader, pct_conv, pct_fc,
                         weights_conv, index_lis_conv, weights_fc, index_lis_fc,
                         device, num_epochs=12, learning_rate=0.001):
    """Prune conv + FC layers to the requested rates, fine-tune, and report.

    Returns ``(pruned_model, accuracy, nonzero_params)``.
    """
    model_new = prune_layer_pct(pct_conv, model, weights_conv, index_lis_conv, 0, device)
    model_new = prune_layer_pct(pct_fc, model_new, weights_fc, index_lis_fc, 1, device)

    non_zero_params = count_nonzero_params(model_new)
    print(f"Number of non-zero parameters: {non_zero_params}")

    train_model(model_new, train_loader, num_epochs, device, learning_rate)
    accuracy = find_accuracy(test_loader, model_new, device)
    print(f"Non-zero parameters: {non_zero_params}, Accuracy: {accuracy}")
    return model_new, accuracy, non_zero_params
