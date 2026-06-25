# Usage walkthrough

This mirrors the run-order of the original Colab notebook
(`notebooks/PPOPCORN.ipynb`), but as reproducible, config-driven scripts.

## 0. Install

```bash
pip install -e .          # from the repo root
```

Pick a config — these set the model, dataset, paths, and all hyperparameters:

| Config                          | Model   | Dataset    | Slider defaults |
|---------------------------------|---------|------------|-----------------|
| `configs/vgg16_cifar10.yaml`    | VGG16   | CIFAR-10   | conv 40 / fc 80 |
| `configs/vgg16_intel.yaml`      | VGG16   | Intel      | conv 40 / fc 80 |
| `configs/alexnet_cifar10.yaml`  | AlexNet | CIFAR-10   | conv 30 / fc 80 |
| `configs/alexnet_intel.yaml`    | AlexNet | Intel      | conv 30 / fc 70 |

```bash
export CFG=configs/vgg16_cifar10.yaml
```

## 1. Data

```bash
python scripts/download_data.py --config $CFG
```

CIFAR-10 downloads automatically into `./data`. For Intel Images, the script
prints Kaggle download instructions; after unzipping you should have:

```
data/intel-image-classification/seg_train/seg_train/<class>/*.jpg
data/intel-image-classification/seg_test/seg_test/<class>/*.jpg
```

## 2. Train the base model

```bash
python scripts/train_base.py --config $CFG               # from scratch
python scripts/train_base.py --config $CFG --pretrained  # ImageNet warm-start
```

Writes `checkpoints/base_<model>_<dataset>.pth`. If you already have a trained
model, point `base_checkpoint` in the config at it and skip this step.

## 3. PPO structured pruning

```bash
python scripts/run_ppo.py --config $CFG
# quick trial: python scripts/run_ppo.py --config $CFG --iters 5
```

Runs the PPO loop over conv filters and FC neurons, then saves the learned
importance-score vectors to `conv_scores_path` / `fc_scores_path`. These can be
reused indefinitely — you do **not** need to re-run PPO to try different
compression rates.

## 4. Compress, fine-tune, evaluate

**Slider mode** (soft-prune to chosen rates, then fine-tune):

```bash
python scripts/compress.py --config $CFG --conv-pct 40 --fc-pct 80
```

Sweep trade-offs by varying the percentages (this is the slider experiment):

```bash
for c in 30 50 80; do
  for f in 30 60 80; do
    python scripts/compress.py --config $CFG --conv-pct $c --fc-pct $f
  done
done
```

**Remove mode** (physically delete negative-score units, shrinking the model):

```bash
python scripts/compress.py --config $CFG --mode remove
```

Evaluate any checkpoint:

```bash
python scripts/evaluate.py --config $CFG \
    --checkpoint ./checkpoints/pruned_vgg16_cifar10.pth
```

## Subclass experiment

To compress a model specialised to a subset of classes, set in the config:

```yaml
subclass: true
classes_to_keep: ["horse", "ship", "bird"]
```

The loaders then restrict both train and test sets to those classes.

## Reproducing the paper

Run steps 1–4 with each config; the slider defaults already match the paper's
reported operating points (Table 1). Expect VGG16/CIFAR-10 ≈ 90.4% accuracy at
conv 40 / fc 80, and the size reductions in Table 2 under `--mode remove` plus
fine-tuning. Exact numbers depend on the base model and hardware (the paper used
an NVIDIA Tesla V100, Ubuntu 22.04, PyTorch).
