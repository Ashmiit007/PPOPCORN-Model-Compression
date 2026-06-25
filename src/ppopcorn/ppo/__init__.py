"""PPO-based structured pruning engine.

- :mod:`core`  — shared PPO update math (advantage, clipped delta, score step).
- :mod:`conv`  — structured pruning of convolutional filters.
- :mod:`fc`    — structured pruning of fully-connected neurons.
"""

from .core import update_delta_w, update_w, calc_num_agents_dropped, calculate_advantage
from .conv import ppo_conv
from .fc import ppo_fc

__all__ = [
    "update_delta_w",
    "update_w",
    "calc_num_agents_dropped",
    "calculate_advantage",
    "ppo_conv",
    "ppo_fc",
]
