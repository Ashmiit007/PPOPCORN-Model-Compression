"""Initialisation of per-unit importance scores (PPO policy parameters).

Every structural unit (a conv filter or an FC neuron) gets a scalar importance
score ``s_j``. Scores are initialised to a constant in [2, 3.9], which under the
sigmoid retention rule corresponds to an 88-98% chance of keeping the unit
(paper §3.2). We return both the nested score lists and the *layer indices*
within ``model.features`` / ``model.classifier`` that they correspond to — the
PPO routines need that index mapping to zero-out the right layers.
"""

from __future__ import annotations

from typing import List, Tuple

import torch.nn as nn


def init_conv_scores(model, init_weight: float = 2.0
                     ) -> Tuple[List[List[float]], List[int]]:
    """Importance scores for every Conv2d in ``model.features``.

    Returns ``(scores, layer_indices)`` where ``scores[k]`` is a list of length
    ``out_channels`` for the k-th conv layer and ``layer_indices[k]`` is its
    position inside ``model.features``.
    """
    scores: List[List[float]] = []
    layer_indices: List[int] = []
    for index, layer in enumerate(model.features):
        if isinstance(layer, nn.Conv2d):
            scores.append([init_weight] * layer.out_channels)
            layer_indices.append(index)
    return scores, layer_indices


def init_fc_scores(model, init_weight: float = 3.9
                   ) -> Tuple[List[List[float]], List[int]]:
    """Importance scores for every Linear layer in ``model.classifier``.

    Returns ``(scores, layer_indices)`` analogous to :func:`init_conv_scores`,
    with one score per ``out_features`` neuron.
    """
    scores: List[List[float]] = []
    layer_indices: List[int] = []
    for index, layer in enumerate(model.classifier):
        if isinstance(layer, nn.Linear):
            scores.append([init_weight] * layer.out_features)
            layer_indices.append(index)
    return scores, layer_indices
