"""Configuration loading and method feature flags."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MethodSpec:
    key: str
    display_name: str
    use_controller: bool
    use_multi_objective: bool
    use_adaptive_mutation: bool


METHOD_SPECS: dict[str, MethodSpec] = {
    "ea": MethodSpec(
        key="ea",
        display_name="EA",
        use_controller=False,
        use_multi_objective=False,
        use_adaptive_mutation=False,
    ),
    "renas": MethodSpec(
        key="renas",
        display_name="RENAS",
        use_controller=True,
        use_multi_objective=False,
        use_adaptive_mutation=False,
    ),
    "renas_mo": MethodSpec(
        key="renas_mo",
        display_name="RENAS-MO",
        use_controller=True,
        use_multi_objective=True,
        use_adaptive_mutation=False,
    ),
    "renas_am": MethodSpec(
        key="renas_am",
        display_name="RENAS-AM",
        use_controller=True,
        use_multi_objective=False,
        use_adaptive_mutation=True,
    ),
    "renas_moam": MethodSpec(
        key="renas_moam",
        display_name="RENAS-MOAM",
        use_controller=True,
        use_multi_objective=True,
        use_adaptive_mutation=True,
    ),
}


@dataclass
class DatasetConfig:
    name: str = "cifar10"
    root: str = "data"
    download_url: str = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    archive_name: str = "cifar-10-python.tar.gz"
    extracted_dir: str = "cifar-10-batches-py"
    train_size: int = 45000
    val_size: int = 5000
    test_size: int = 10000
    image_size: int = 32
    num_classes: int = 10
    num_workers: int = 2
    pin_memory: bool = True
    mean: list[float] = field(default_factory=lambda: [0.4914, 0.4822, 0.4465])
    std: list[float] = field(default_factory=lambda: [0.2470, 0.2435, 0.2616])


@dataclass
class SearchConfig:
    search_iterations: int = 300
    population_size: int = 20
    tournament_sample_size: int = 10
    num_blocks_per_cell: int = 5
    init_channels: int = 16
    num_cells: int = 2
    batch_size: int = 64
    eval_epochs: int = 1
    child_finetune_epochs: int = 1
    learning_rate: float = 0.025
    momentum: float = 0.9
    weight_decay: float = 3e-4
    label_smoothing: float = 0.0
    max_train_batches_per_epoch: int | None = 20
    max_val_batches: int | None = 20
    base_mutation_rate: float = 0.4
    top_k_candidates: int = 5
    allow_parameter_inheritance: bool = True


@dataclass
class RetrainConfig:
    init_channels: int = 16
    num_cells: int = 2
    batch_size: int = 64
    epochs: int = 80
    learning_rate: float = 0.05
    min_learning_rate: float = 0.0
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.0
    cutout: bool = False
    cutout_length: int = 16
    max_train_batches_per_epoch: int | None = None
    max_val_batches: int | None = None
    max_test_batches: int | None = None


@dataclass
class ControllerConfig:
    embedding_dim: int = 32
    hidden_dim: int = 64
    learning_rate: float = 0.005
    weight_decay: float = 0.0
    baseline_momentum: float = 0.9
    entropy_weight: float = 1e-3
    grad_clip_norm: float = 5.0


@dataclass
class MultiObjectiveConfig:
    weight_accuracy: float = 0.7
    weight_params: float = 0.15
    weight_flops: float = 0.15


@dataclass
class AdaptiveMutationConfig:
    p_min: float = 0.2
    p_max: float = 1.0
    diversity_weight: float = 0.35
    target_diversity: float = 0.35


@dataclass
class RuntimeConfig:
    num_seeds: int = 1
    base_seed: int = 3407
    seed_offset: int = 0
    deterministic: bool = True
    save_top_k: int = 5
    output_root: str = "outputs"
    log_level: str = "INFO"
    fail_fast: bool = False
    mpl_config_dir: str = "outputs/.mplconfig"


@dataclass
class ExperimentConfig:
    preset_name: str = "minimal"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    retrain: RetrainConfig = field(default_factory=RetrainConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    multi_objective: MultiObjectiveConfig = field(default_factory=MultiObjectiveConfig)
    adaptive_mutation: AdaptiveMutationConfig = field(default_factory=AdaptiveMutationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _update_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if not hasattr(instance, key):
            continue
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def load_config(config_path: str | Path) -> ExperimentConfig:
    config = ExperimentConfig()
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return _update_dataclass(config, raw)


def save_config(config: ExperimentConfig, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return asdict(config)


def clone_config(config: ExperimentConfig) -> ExperimentConfig:
    return deepcopy(config)


def get_method_spec(method: str) -> MethodSpec:
    normalized = method.lower()
    if normalized not in METHOD_SPECS:
        valid = ", ".join(sorted(METHOD_SPECS))
        raise ValueError(f"Unsupported method '{method}'. Expected one of: {valid}.")
    return METHOD_SPECS[normalized]


def resolve_preset_config_path(preset: str, explicit_config: str | None = None) -> Path:
    if explicit_config:
        return Path(explicit_config)
    return Path("configs") / f"{preset}.yaml"


def resolved_seeds(config: ExperimentConfig, seed_override: int | None = None) -> list[int]:
    if seed_override is not None:
        return [seed_override]
    start = config.runtime.base_seed + config.runtime.seed_offset
    return [start + offset for offset in range(config.runtime.num_seeds)]
