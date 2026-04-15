# RENAS-MOAM CIFAR-10 Thesis Codebase

This repository is a complete, terminal-runnable PyTorch research codebase for an undergraduate thesis on CIFAR-10 neural architecture search. It implements a simplified, reproducible RENAS-style pipeline with:

- Cell-based neural architecture search
- Tournament-based evolutionary search
- A lightweight REINFORCE mutation controller
- Weighted multi-objective fitness
- Adaptive mutation rate
- Practical partial parameter inheritance
- CSV/JSON logging and automatic figure generation

The implemented methods are:

- `EA`: tournament evolution with random mutation and validation accuracy fitness
- `RENAS`: RL-guided mutation with validation accuracy fitness
- `RENAS-MO`: RL-guided mutation with multi-objective fitness
- `RENAS-AM`: RL-guided mutation with adaptive mutation rate
- `RENAS-MOAM`: RL-guided mutation with multi-objective fitness and adaptive mutation rate

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── configs
│   ├── minimal.yaml
│   └── standard.yaml
├── data
├── outputs
├── run_ablation.py
├── run_all_baselines.py
├── run_search.py
├── retrain_best.py
├── make_figures.py
├── scripts
│   └── README.md
└── src
    ├── __init__.py
    ├── config.py
    ├── workflows.py
    ├── controllers
    │   ├── __init__.py
    │   └── policy_controller.py
    ├── data
    │   ├── __init__.py
    │   └── cifar10.py
    ├── models
    │   ├── __init__.py
    │   ├── cell_network.py
    │   └── operations.py
    ├── search
    │   ├── __init__.py
    │   ├── evolution.py
    │   └── types.py
    ├── search_space
    │   ├── __init__.py
    │   ├── architecture.py
    │   └── mutation.py
    ├── trainers
    │   ├── __init__.py
    │   ├── candidate_evaluator.py
    │   ├── common.py
    │   └── retrainer.py
    ├── utils
    │   ├── __init__.py
    │   ├── device.py
    │   ├── flops.py
    │   ├── inheritance.py
    │   ├── io.py
    │   ├── logging_utils.py
    │   ├── metrics.py
    │   └── reproducibility.py
    └── visualization
        ├── __init__.py
        └── plots.py
```

## Environment Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

The project uses a self-contained CIFAR-10 data loader, so `torchvision` is not required.

## Dataset Preparation

The code only supports CIFAR-10.

- If `data/cifar-10-batches-py/` already exists, it is reused.
- Otherwise the code downloads `cifar-10-python.tar.gz` automatically into `data/` and extracts it.

The split is fixed to:

- 45,000 training images
- 5,000 validation images
- 10,000 test images

## How To Run

### Minimal preset

```bash
python run_search.py --method renas_moam --preset minimal --device auto
python retrain_best.py --method renas_moam --preset minimal --device auto
```

### Standard preset

```bash
python run_search.py --method renas_moam --preset standard --device auto
python retrain_best.py --method renas_moam --preset standard --device auto
```

### Final formal rerun preset

```bash
python run_all_baselines.py --preset final_rerun_800_s5 --device auto
```

This preset uses:

- `search_iterations = 800`
- `retrain.epochs = 120`
- `multi_objective = 0.8 / 0.1 / 0.1`
- `num_seeds = 5`
- `output_root = outputs/final_rerun_800_s5`

### Run all comparison methods

```bash
python run_all_baselines.py --preset minimal --device auto
```

This runs:

- `EA`
- `RENAS`
- `RENAS-MO`
- `RENAS-AM`
- `RENAS-MOAM`

### Run ablation

```bash
python run_ablation.py --preset minimal --device auto
```

This runs:

- `RENAS`
- `RENAS-MO`
- `RENAS-AM`
- `RENAS-MOAM`

### Generate figures

```bash
python make_figures.py --results_dir outputs/...
```

Point `--results_dir` at either:

- A single run directory such as `outputs/20260326_120000_renas_moam_minimal_seed3407`
- A comparison suite directory created by `run_all_baselines.py` or `run_ablation.py`
- A broader output directory if you want recursive multi-run aggregation

## Device Options

Every main script supports:

- `--device auto`
- `--device cpu`
- `--device cuda`

Behavior:

- `auto`: use CUDA if available, otherwise CPU
- `cpu`: force CPU
- `cuda`: force CUDA and raise a clear error if CUDA is unavailable

The resolved device is logged in every run summary and run log.

## Output Layout

Each experiment run is stored under:

```text
outputs/final_rerun_800_s5/{METHOD}/seed_{seed}/
```

Each run contains:

- `config.yaml`
- `run_info.json`
- `summary.csv`
- `summary.json`
- `search/`
- `search/checkpoints/`
- `retrain/`
- `plots/`

Saved artifacts include:

- Active config copy at the seed root
- Search log at `search/search_log.csv`
- Retraining log at `retrain/training_log.csv`
- Run summary at the seed root
- Search artifacts in `search/`
- Best search checkpoint in `search/checkpoints/`
- Best retraining checkpoint in `retrain/checkpoint_best.pth`
- Thesis-ready PNG figures in `plots/`

The aggregate outputs for a full rerun are written under:

```text
outputs/final_rerun_800_s5/aggregate/
```

## Logging And Figures

### Search logs

`search/search_log.csv` stores per-iteration search information including:

- parent/child IDs
- fitness
- validation accuracy
- parameter count
- FLOPs
- mutation rate
- population diversity
- reward
- replacement result
- elapsed time

### Retraining logs

`retrain/training_log.csv` stores:

- train/val loss
- train/val accuracy
- test accuracy
- learning rate
- elapsed time

### Automatic figures

Single-run figures:

- `train_val_accuracy_curve.png`
- `train_val_loss_curve.png`
- `search_best_fitness_curve.png`
- `search_best_val_acc_curve.png`
- `search_diversity_curve.png`
- `params_flops_accuracy_scatter.png`

Comparison figures:

- `baseline_comparison.png`
- `baseline_comparison.csv`
- `ablation_comparison.png`
- `ablation_comparison.csv`
- `mean_std_comparison.png`

## Notes On The Simplified RENAS Design

This codebase is thesis-oriented rather than CVPR-exact. The implementation intentionally prioritizes:

- Reproducibility
- Readability
- Modular code
- Robust logging
- End-to-end executability

The controller is a lightweight policy-gradient mutation policy, not an exact paper reproduction. Parameter inheritance is partial and shape-safe rather than aggressively optimized. FLOPs are estimated consistently on CIFAR-10 input shape `(1, 3, 32, 32)`.
