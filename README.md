# PPOPCORN — Reinforcement Learning-Driven Model Compression

### Structured Layer-Wise Parameter Pruning with Proximal Policy Optimization

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Venue: FAIA / ECAI](https://img.shields.io/badge/venue-FAIA%20%2F%20ECAI-success.svg)](paper/FAIA-413-FAIA251114.pdf)

> Official implementation of the paper **"Reinforcement Learning-Driven Model
> Compression: Structured Layer-Wise Parameter Pruning"** — Ashmit Gupta, Anany
> Dhamija, Manik Gupta, Parul Kukrety, Shashi Shekhar Jha, Sudeepta Mishra
> (Indian Institute of Technology Ropar). 📄 [Read the paper](paper/FAIA-413-FAIA251114.pdf).

---

## Overview

Deep CNNs are notoriously parameter-inefficient, which makes them hard to deploy
on resource-constrained devices. **PPOPCORN** is a parameter-reduction framework
that performs **layer-wise structured pruning** of trained models using
**Reinforcement Learning**.

The core idea:

1. **Importance scores as a policy.** Every structural unit — a convolutional
   *filter* or a fully-connected *neuron* — is assigned a learnable importance
   score `s_j`. A sigmoid turns each score into a *retention probability*.
2. **PPO learns what to prune.** Pruning decisions are sampled from a Bernoulli
   distribution over those probabilities. The pruned network is scored with an
   **accuracy-aware reward**, and the scores are updated with a **PPO clipped
   objective** — units that hurt accuracy when dropped get pushed up, redundant
   ones drift negative.
3. **A compression slider gives you control.** Given the learned scores, a slider
   prunes a **user-defined percentage** of units, distributed across layers in
   proportion to each layer's share of negative scores. Convolutional and dense
   layers are controlled independently.

The framework targets **both** the feature-extraction (conv) and decision-making
(dense) layers — unlike many prior methods that only prune convolutions.

```
                ┌─────────────────────────┐        ┌──────────────────────┐
 Trained model  │  PPO Structured Pruning │ scores │  Compression Slider  │  Compressed
 ─────────────► │  (filters + neurons)    ├───────►│  (user-defined %)    ├──────────────►
                │  accuracy-aware reward  │        │  prune ∝ neg. scores │   model
                └─────────────────────────┘        └──────────────────────┘
```

## Results

Performance and compression for VGG16 and AlexNet (paper, Table 1):

| Model            | Dataset    | Accuracy (%) | Conv compr. (%) | FC compr. (%) |
|------------------|------------|:------------:|:---------------:|:-------------:|
| VGG16 (base)     | CIFAR-10   | 94.34        | –               | –             |
| **VGG16 (ours)** | CIFAR-10   | **90.39**    | 40              | 80            |
| VGG16 (base)     | Intel      | 92.17        | –               | –             |
| **VGG16 (ours)** | Intel      | **90.87**    | 40              | 80            |
| AlexNet (base)   | CIFAR-10   | 92.03        | –               | –             |
| **AlexNet (ours)**| CIFAR-10  | **89.19**    | 30              | 80            |
| AlexNet (base)   | Intel      | 93.37        | –               | –             |
| **AlexNet (ours)**| Intel     | **91.40**    | 30              | 70            |

Model-size reduction on CIFAR-10 (paper, Table 2):

| Model            | Accuracy (%) | Size (MB) |
|------------------|:------------:|:---------:|
| VGG16 (base)     | 94.34        | 512       |
| **VGG16 (ours)** | 90.39        | **112.8** |
| AlexNet (base)   | 92.03        | 244       |
| **AlexNet (ours)**| 89.19       | **51**    |

Headline trade-offs vs. baselines (paper, Table 3): **VGG16 → 85.14% total
compression at −2.08% accuracy**, **AlexNet → 77.67% at −2.84%**.

## Repository layout

```
src/ppopcorn/        Installable package
  config.py            YAML config + device/seed helpers
  data.py              CIFAR-10 / Intel loaders (+ subclass experiment)
  models.py            VGG16 / AlexNet builders, checkpoint I/O
  utils.py             sigmoid, train/eval loops, metrics
  importance.py        per-unit importance-score initialisation
  ppo/core.py          PPO update math (advantage, clipped delta, score step)
  ppo/conv.py          structured pruning of conv filters
  ppo/fc.py            structured pruning of FC neurons
  slider.py            compression slider (user-defined rates)
  prune.py             physical channel/neuron removal + rewiring
scripts/             download_data, train_base, run_ppo, compress, evaluate
configs/             vgg16/alexnet × cifar10/intel YAMLs
notebooks/           original Colab notebook (reference)
paper/               the published paper (PDF)
docs/                METHOD.md (the algorithm), USAGE.md (walkthrough)
```

## Installation

```bash
git clone git@github.com:Ashmiit007/PPOPCORN-Model-Compression.git
cd PPOPCORN-Model-Compression

python -m venv .venv && source .venv/bin/activate
pip install -e .            # installs the `ppopcorn` package + dependencies
# or: pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for the PPO and fine-tuning steps
(the paper used an NVIDIA Tesla V100). The pipeline also runs on CPU for small
smoke tests.

## Quickstart

The pipeline is four steps, all driven by a single config file:

```bash
CFG=configs/vgg16_cifar10.yaml

# 1) Get the data (CIFAR-10 auto-downloads; Intel prints Kaggle instructions)
python scripts/download_data.py --config $CFG

# 2) Train the base (uncompressed) model — or drop in your own checkpoint
python scripts/train_base.py --config $CFG          # add --pretrained to warm-start

# 3) Run PPO structured pruning -> saves learned importance scores
python scripts/run_ppo.py --config $CFG

# 4) Compress with the slider, fine-tune, and evaluate
python scripts/compress.py --config $CFG --conv-pct 40 --fc-pct 80

# (optional) evaluate any checkpoint
python scripts/evaluate.py --config $CFG --checkpoint ./checkpoints/pruned_vgg16_cifar10.pth
```

To actually shrink the model on disk (physically remove negative-score units):

```bash
python scripts/compress.py --config $CFG --mode remove
```

See **[docs/USAGE.md](docs/USAGE.md)** for a full walkthrough and
**[docs/METHOD.md](docs/METHOD.md)** for the math behind the method.

## Datasets & checkpoints

Large binaries are **not** committed (see `.gitignore`). CIFAR-10 downloads
automatically; the [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
dataset is fetched from Kaggle (instructions printed by `download_data.py`).
Base and pruned `.pth` checkpoints are written to `checkpoints/`.

## Citation

```bibtex
@inproceedings{gupta2025ppopcorn,
  title     = {Reinforcement Learning-Driven Model Compression: Structured Layer-Wise Parameter Pruning},
  author    = {Gupta, Ashmit and Dhamija, Anany and Gupta, Manik and Kukrety, Parul and Jha, Shashi Shekhar and Mishra, Sudeepta},
  booktitle = {Frontiers in Artificial Intelligence and Applications (FAIA)},
  year      = {2025},
  publisher = {IOS Press}
}
```

## License

Released under the [MIT License](LICENSE).
