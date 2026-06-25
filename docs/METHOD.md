# Method

This document summarises the algorithm implemented in `src/ppopcorn/`, mapping
the paper's formulation to the code. See the
[paper](../paper/FAIA-413-FAIA251114.pdf) for full derivations.

## Problem: pruning as a Markov Decision Process

Network pruning is framed as an MDP in which an agent iteratively decides, for
every structural **unit** (a convolutional *filter* or a dense *neuron*),
whether to keep or remove it.

### State

Each layer `i` has a vector `v_i ∈ R^{L_i}`, where `L_i` is the number of units
in that layer. Element `s_j` is the **importance score** of unit `j` — higher
means more critical. The full network state is `S = {v_1, …, v_N}`.

Scores are *not* static; they are learned. They are initialised to a constant in
`[2, 3.9]`, which under the retention rule below corresponds to keeping each unit
with probability **88–98%**.

> Code: `importance.init_conv_scores` (init `2.0`), `importance.init_fc_scores`
> (init `3.9`).

### Action

The retention probability of unit `j` is

```
p_j = sigmoid(s_j)
```

and the pruning action is sampled `x_{i,j} ~ Bernoulli(p_j)`. A unit with
`x = 0` (in the code: a "drop" decision of `1`) is removed for that rollout.

> Code: `utils.sigmoid`, `ppo.conv.ppo_drop_conv`, `ppo.fc.ppo_drop_fc`.

### Reward

After a sequence of actions, the pruned network is evaluated on a batch. The
accuracy reward (paper Eq. 4) is

```
R_acc = #correct − κ · #incorrect        (per sample, normalised by batch size)
```

with `κ > 0` (default `κ = 200`, i.e. `reward_lambda = -200`). A large penalty
for misclassification discourages destructive pruning. Per-layer reward is the
batch reward scaled by how many units that layer dropped.

> Code: `ppo.conv.calculate_reward_conv`, `ppo.conv.calculate_layer_reward_conv`
> (and the `fc` equivalents).

## Policy optimisation (PPO)

Importance scores are the trainable policy parameters. With a running-baseline
advantage `Â_t = R_t − b` (paper Eq. 6) and probability ratio
`r_t = π(s_t) / π_old(s_t)` (Eq. 7), the PPO clipped objective (Eq. 8) is

```
L_CLIP(s) = E_t[ min( r_t Â_t , clip(r_t, 1−ε, 1+ε) Â_t ) ]
```

The gradient is applied only inside the unclipped region (Eq. 9) and scores are
updated by gradient descent (Eq. 10). Default `ε = 0.2`.

> Code: `ppo.core.calculate_advantage`, `ppo.core.update_delta_w`,
> `ppo.core.update_w`. The conv and FC layer groups are optimised separately by
> `ppo.conv.ppo_conv` and `ppo.fc.ppo_fc` (FC uses a larger score learning rate).

## Compression slider

After PPO converges, some scores are negative — these mark the least important
units. To hit a **user-defined** compression `P%`:

1. Count negative scores per layer; let layer `i` hold a fraction `r_i` of all
   negatives.
2. Total units to prune `N_prune = ⌈P/100 · N_total⌉`; allocate
   `N_{i,prune} = ⌈r_i · N_prune⌉` to each layer.
3. Within each layer, prune the units with the **smallest** scores first.

Convolutional and dense layers are sliders controlled independently, enabling
fine-grained, targeted compression.

**Worked example (paper §3.4).** Negatives per layer `(2, 4, 2)` → ratios
`(0.25, 0.5, 0.25)`. To prune 16 units total: `(4, 8, 4)`.

> Code: `slider.prune_agents_ratio_negatives`, `slider.prune_complete_model`.

## Soft vs. physical pruning

- **Soft pruning** (slider): selected units are *zeroed* (`zero_out_channel` /
  `zero_out_neuron`). This is used to sweep accuracy-vs-compression trade-offs
  and during PPO rollouts.
- **Physical removal** (`prune.py`): units with negative scores are *deleted* and
  adjacent layers are rewired (conv in-channels / next Linear in-features),
  actually reducing parameter count and on-disk size. A short fine-tune recovers
  accuracy.

> Code: `prune.drop_channels_final` + `prune.drop_final_channels_layer` (conv),
> `prune.drop_neurons_final` + `prune.remove_neurons` (dense).
