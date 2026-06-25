"""Shared PPO update math (the notebook's ``#common`` block, cell 23).

These functions are identical for convolutional filters and FC neurons — both
treat each unit as an independent agent whose importance score is the policy
parameter. The math implements the PPO clipped surrogate gradient (paper Eq. 8-10).

Naming follows the paper/notebook convention:
- ``weights``       : current importance scores ``s_j`` (nested per-layer lists)
- ``prev_weights``  : scores from the previous PPO iteration
- ``agents_dropped``: per-unit Bernoulli action (1 = pruned, 0 = retained)
- ``advantage``     : per-layer advantage estimate ``A_t = R_t - b``
"""

from __future__ import annotations

from typing import List

from ..utils import sigmoid


def update_delta_w(delta_w, layer_reward, agents_dropped, weights, prev_weights,
                   advantage, eps: float = 0.2):
    """Accumulate the PPO clipped-objective gradient into ``delta_w``.

    For each unit, the probability ratio ``r_t`` compares the action's
    probability under the current vs previous scores. The gradient is only
    applied inside the unclipped region (paper Eq. 9); otherwise it is zero.
    """
    for layer_ind, layer in enumerate(agents_dropped):
        for agent_ind, is_agent_dropped in enumerate(layer):
            weight = weights[layer_ind][agent_ind]
            prev_wt = prev_weights[layer_ind][agent_ind]
            if is_agent_dropped == 1:
                prob_ratio = (1 - sigmoid(weight)) / (1 - sigmoid(prev_wt))
            else:
                prob_ratio = sigmoid(weight) / sigmoid(prev_wt)

            if (advantage[layer_ind] > 0 and prob_ratio < 1 + eps) or (
                advantage[layer_ind] < 0 and prob_ratio > 1 - eps
            ):
                if is_agent_dropped == 1:
                    delta_w[layer_ind][agent_ind] += (
                        (-1) * advantage[layer_ind] * prob_ratio * sigmoid(weight)
                        * ((sigmoid(weight) - 1) / (1 - sigmoid(prev_wt)))
                    )
                elif is_agent_dropped == 0:
                    delta_w[layer_ind][agent_ind] += (
                        (-1) * advantage[layer_ind] * prob_ratio * sigmoid(weight)
                        * ((1 - sigmoid(weight)) / sigmoid(prev_wt))
                    )
    return delta_w


def update_w(delta_w, weights, learning_rate: float = 0.01):
    """Gradient-descent step on the importance scores (paper Eq. 10)."""
    for layer_ind, layer in enumerate(weights):
        for agent_ind, _ in enumerate(layer):
            weights[layer_ind][agent_ind] -= learning_rate * delta_w[layer_ind][agent_ind]
    return weights


def calc_num_agents_dropped(agents_dropped) -> int:
    """Total number of units pruned across all layers in one rollout."""
    return sum(sum(layer) for layer in agents_dropped)


def calculate_advantage(layer_reward, total_layer_reward_per_iteration,
                        iter_cnt) -> List[float]:
    """Advantage = layer reward minus running mean baseline (paper Eq. 6)."""
    advantage = []
    for i in range(len(layer_reward)):
        advantage.append(
            layer_reward[i] - (total_layer_reward_per_iteration[i] / iter_cnt)
        )
    return advantage
