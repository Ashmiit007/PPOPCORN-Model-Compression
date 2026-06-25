"""PPOPCORN — Reinforcement Learning-Driven Model Compression.

Structured, layer-wise parameter pruning of CNNs using Proximal Policy
Optimization (PPO). A learnable importance score is attached to every
structural unit (convolutional filter / fully-connected neuron); the scores are
optimised with a PPO-style clipped objective driven by an accuracy-aware reward,
and a *compression slider* then prunes units in proportion to each layer's share
of negative scores, giving user-defined compression rates.

Reference paper:
    Gupta, Dhamija, Gupta, Kukrety, Jha, Mishra.
    "Reinforcement Learning-Driven Model Compression: Structured Layer-Wise
    Parameter Pruning." Frontiers in Artificial Intelligence and Applications.
"""

from .config import Config, load_config, get_device, set_seed
from .importance import init_conv_scores, init_fc_scores

__all__ = [
    "Config",
    "load_config",
    "get_device",
    "set_seed",
    "init_conv_scores",
    "init_fc_scores",
]

__version__ = "0.1.0"
