"""End-to-end experiment orchestration."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import (
    ExperimentConfig,
    clone_config,
    get_method_spec,
    load_config,
    resolve_preset_config_path,
    resolved_seeds,
    save_config,
)
from src.data.cifar10 import CIFAR10DataModule
from src.search.evolution import RegularizedEvolutionSearcher
from src.search_space.architecture import CellArchitecture
from src.trainers.candidate_evaluator import CandidateEvaluator
from src.trainers.retrainer import Retrainer
from src.utils.device import resolve_device
from src.utils.io import ensure_dir, find_latest_run_dir, load_json, save_json, timestamp_now
from src.utils.logging_utils import CSVLogger, build_logger
from src.utils.reproducibility import set_global_seed
from src.visualization.plots import generate_single_run_figures, generate_suite_figures


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    config_dir: Path
    logs_dir: Path
    checkpoint_dir: Path
    figure_dir: Path
    architecture_dir: Path
    summary_dir: Path
    config: ExperimentConfig
    config_path: Path
    device: Any
    actual_device: str
    seed: int
    method_key: str
    method_name: str
    preset: str
    logger: Any


def _write_summary(summary_dir: Path, summary_row: dict[str, Any]) -> None:
    ensure_dir(summary_dir)
    save_json(summary_row, summary_dir / "summary.json")
    with (summary_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)


def _read_summary(summary_dir: Path) -> dict[str, Any]:
    summary_path = summary_dir / "summary.json"
    if summary_path.exists():
        return load_json(summary_path)
    return {}


def _create_suite_dir(output_root: str | Path, suite_name: str, preset: str) -> Path:
    suite_dir = Path(output_root) / f"{timestamp_now()}_{suite_name}_{preset}"
    ensure_dir(suite_dir / "figures")
    ensure_dir(suite_dir / "summaries")
    return suite_dir


def _save_suite_manifest(
    suite_dir: Path,
    run_dirs: list[Path],
    methods: list[str],
    preset: str,
    failures: list[dict[str, Any]] | None = None,
) -> None:
    save_json(
        {
            "run_dirs": [str(run_dir) for run_dir in run_dirs],
            "methods": methods,
            "preset": preset,
            "failures": failures or [],
        },
        suite_dir / "suite_manifest.json",
    )


def _parse_seed_from_run_dir(run_dir: Path) -> int:
    match = re.search(r"seed(\d+)$", run_dir.name)
    if not match:
        raise ValueError(f"Unable to parse seed from run directory name: {run_dir.name}")
    return int(match.group(1))


def _find_run_for_seed(output_root: str | Path, method_key: str, preset: str, seed: int) -> Path | None:
    root = Path(output_root)
    pattern = f"*_{method_key}_{preset}_seed{seed}"
    candidates = [path for path in root.glob(pattern) if path.is_dir()]
    if not candidates:
        return None
    return sorted(candidates)[-1]


def create_run_context(
    method_key: str,
    preset: str,
    device_arg: str,
    seed: int,
    config_path: str | Path | None = None,
    output_root: str | None = None,
    timestamp: str | None = None,
    existing_run_dir: str | Path | None = None,
) -> RunContext:
    method_spec = get_method_spec(method_key)
    resolved_config_path = Path(config_path) if config_path is not None else resolve_preset_config_path(preset)
    if existing_run_dir is not None:
        run_dir = Path(existing_run_dir)
        active_config_path = run_dir / "configs" / "active_config.yaml"
        if active_config_path.exists():
            resolved_config_path = active_config_path
        config = load_config(resolved_config_path)
        run_id = run_dir.name
    else:
        config = load_config(resolved_config_path)
        timestamp_value = timestamp or timestamp_now()
        run_id = f"{timestamp_value}_{method_key}_{preset}_seed{seed}"
        output_root_path = Path(output_root or config.runtime.output_root)
        run_dir = output_root_path / run_id

    config = clone_config(config)
    config.preset_name = preset
    run_dir.mkdir(parents=True, exist_ok=True)
    config_dir = ensure_dir(run_dir / "configs")
    logs_dir = ensure_dir(run_dir / "logs")
    checkpoint_dir = ensure_dir(run_dir / "checkpoints")
    figure_dir = ensure_dir(run_dir / "figures")
    architecture_dir = ensure_dir(run_dir / "architectures")
    summary_dir = ensure_dir(run_dir / "summaries")
    save_config(config, config_dir / "active_config.yaml")

    device, actual_device = resolve_device(device_arg)
    logger = build_logger(run_id, logs_dir / "run.log", level=config.runtime.log_level)
    logger.info("Run directory: %s", run_dir)
    logger.info("Method: %s | Seed: %s | Preset: %s", method_spec.display_name, seed, preset)
    logger.info("Resolved device: %s", actual_device)

    return RunContext(
        run_id=run_id,
        run_dir=run_dir,
        config_dir=config_dir,
        logs_dir=logs_dir,
        checkpoint_dir=checkpoint_dir,
        figure_dir=figure_dir,
        architecture_dir=architecture_dir,
        summary_dir=summary_dir,
        config=config,
        config_path=resolved_config_path,
        device=device,
        actual_device=actual_device,
        seed=seed,
        method_key=method_key,
        method_name=method_spec.display_name,
        preset=preset,
        logger=logger,
    )


def run_search_for_context(context: RunContext) -> dict[str, Any]:
    set_global_seed(context.seed, deterministic=context.config.runtime.deterministic)
    data_module = CIFAR10DataModule(context.config.dataset, context.seed)
    evaluator = CandidateEvaluator(context.config, data_module, context.device, context.logger)
    search_logger = CSVLogger(context.logs_dir / "search_log.csv")
    searcher = RegularizedEvolutionSearcher(
        config=context.config,
        method_spec=get_method_spec(context.method_key),
        evaluator=evaluator,
        device=context.device,
        logger=context.logger,
        search_logger=search_logger,
        run_id=context.run_id,
        method=context.method_name,
        seed=context.seed,
        checkpoint_dir=context.checkpoint_dir,
        architecture_dir=context.architecture_dir,
    )
    search_result = searcher.search()
    search_logger.close()

    summary_row = {
        "run_id": context.run_id,
        "method": context.method_name,
        "method_key": context.method_key,
        "seed": context.seed,
        "preset": context.preset,
        "device": context.actual_device,
        "config_path": str(context.config_path),
        "best_architecture_id": search_result.best_candidate.arch_id,
        "best_search_val_acc": search_result.best_candidate.val_acc,
        "best_search_fitness": search_result.best_candidate.fitness,
        "final_test_acc": None,
        "params": search_result.best_candidate.params,
        "flops": search_result.best_candidate.flops,
        "search_time": search_result.search_time,
        "retrain_time": None,
        "search_checkpoint_path": search_result.best_checkpoint_path,
        "retrain_checkpoint_path": None,
    }
    _write_summary(context.summary_dir, summary_row)
    generate_single_run_figures(context.run_dir)
    return summary_row


def run_retrain_for_context(context: RunContext) -> dict[str, Any]:
    set_global_seed(context.seed, deterministic=context.config.runtime.deterministic)
    best_architecture_payload = load_json(context.architecture_dir / "best_architecture.json")
    architecture_dict = (
        best_architecture_payload["architecture"]
        if "architecture" in best_architecture_payload
        else best_architecture_payload
    )
    architecture = CellArchitecture.from_dict(architecture_dict)

    data_module = CIFAR10DataModule(context.config.dataset, context.seed)
    retrainer = Retrainer(context.config, data_module, context.device, context.logger)
    training_logger = CSVLogger(context.logs_dir / "training_log.csv")
    retrain_result = retrainer.retrain(
        architecture=architecture,
        run_id=context.run_id,
        method=context.method_name,
        seed=context.seed,
        training_logger=training_logger,
        checkpoint_path=context.checkpoint_dir / "final_retrained_model.pt",
    )
    training_logger.close()

    summary_row = _read_summary(context.summary_dir)
    summary_row.update(
        {
            "run_id": context.run_id,
            "method": context.method_name,
            "method_key": context.method_key,
            "seed": context.seed,
            "preset": context.preset,
            "device": context.actual_device,
            "config_path": str(context.config_path),
            "best_architecture_id": architecture.arch_id,
            "best_search_val_acc": summary_row.get("best_search_val_acc"),
            "best_search_fitness": summary_row.get("best_search_fitness"),
            "search_time": summary_row.get("search_time"),
            "final_test_acc": retrain_result.final_test_acc,
            "params": retrain_result.params,
            "flops": retrain_result.flops,
            "retrain_time": retrain_result.retrain_time,
            "retrain_checkpoint_path": retrain_result.checkpoint_path,
        }
    )
    _write_summary(context.summary_dir, summary_row)
    generate_single_run_figures(context.run_dir)
    return summary_row


def run_full_experiment(
    method_key: str,
    preset: str,
    device_arg: str,
    seed: int,
    config_path: str | Path | None = None,
    output_root: str | None = None,
    timestamp: str | None = None,
) -> Path:
    context = create_run_context(
        method_key=method_key,
        preset=preset,
        device_arg=device_arg,
        seed=seed,
        config_path=config_path,
        output_root=output_root,
        timestamp=timestamp,
    )
    run_search_for_context(context)
    run_retrain_for_context(context)
    return context.run_dir


def run_search_suite(
    method_key: str,
    preset: str,
    device_arg: str,
    config_path: str | Path | None = None,
    output_root: str | None = None,
    seed_override: int | None = None,
) -> tuple[list[Path], Path | None]:
    resolved_config_path = Path(config_path) if config_path is not None else resolve_preset_config_path(preset)
    base_config = load_config(resolved_config_path)
    seeds = resolved_seeds(base_config, seed_override)
    suite_timestamp = timestamp_now()
    run_dirs: list[Path] = []
    for seed in seeds:
        context = create_run_context(
            method_key=method_key,
            preset=preset,
            device_arg=device_arg,
            seed=seed,
            config_path=resolved_config_path,
            output_root=output_root,
            timestamp=suite_timestamp,
        )
        run_search_for_context(context)
        run_dirs.append(context.run_dir)

    suite_dir = None
    if len(run_dirs) > 1:
        suite_dir = _create_suite_dir(output_root or base_config.runtime.output_root, f"{method_key}_search", preset)
        _save_suite_manifest(suite_dir, run_dirs, [method_key], preset)
        generate_suite_figures(suite_dir, run_dirs)
    return run_dirs, suite_dir


def run_retrain_suite(
    method_key: str,
    preset: str,
    device_arg: str,
    config_path: str | Path | None = None,
    output_root: str | None = None,
    seed_override: int | None = None,
    run_dir: str | Path | None = None,
) -> tuple[list[Path], Path | None]:
    resolved_config_path = Path(config_path) if config_path is not None else resolve_preset_config_path(preset)
    base_config = load_config(resolved_config_path)
    seeds = resolved_seeds(base_config, seed_override)
    output_root_value = output_root or base_config.runtime.output_root
    run_dirs: list[Path] = []

    if run_dir is not None:
        candidate_run_dirs = [Path(run_dir)]
    else:
        candidate_run_dirs = []
        for seed in seeds:
            latest = _find_run_for_seed(output_root_value, method_key, preset, seed)
            if latest is None or not (latest / "architectures" / "best_architecture.json").exists():
                latest = run_full_experiment(
                    method_key=method_key,
                    preset=preset,
                    device_arg=device_arg,
                    seed=seed,
                    config_path=resolved_config_path,
                    output_root=output_root_value,
                )
            candidate_run_dirs.append(latest)

    for existing_run_dir in candidate_run_dirs:
        context = create_run_context(
            method_key=method_key,
            preset=preset,
            device_arg=device_arg,
            seed=_parse_seed_from_run_dir(Path(existing_run_dir)),
            config_path=resolved_config_path,
            output_root=output_root_value,
            existing_run_dir=existing_run_dir,
        )
        if not (context.architecture_dir / "best_architecture.json").exists():
            run_search_for_context(context)
        run_retrain_for_context(context)
        run_dirs.append(context.run_dir)

    suite_dir = None
    if len(run_dirs) > 1:
        suite_dir = _create_suite_dir(output_root_value, f"{method_key}_retrain", preset)
        _save_suite_manifest(suite_dir, run_dirs, [method_key], preset)
        generate_suite_figures(suite_dir, run_dirs)
    return run_dirs, suite_dir


def run_method_group(
    method_keys: list[str],
    preset: str,
    device_arg: str,
    suite_name: str,
    config_path: str | Path | None = None,
    output_root: str | None = None,
    seed_override: int | None = None,
) -> tuple[Path, list[Path], list[dict[str, Any]]]:
    resolved_config_path = Path(config_path) if config_path is not None else resolve_preset_config_path(preset)
    base_config = load_config(resolved_config_path)
    seeds = resolved_seeds(base_config, seed_override)
    output_root_value = output_root or base_config.runtime.output_root
    suite_timestamp = timestamp_now()

    run_dirs: list[Path] = []
    failures: list[dict[str, Any]] = []
    for method_key in method_keys:
        for seed in seeds:
            try:
                run_dir = run_full_experiment(
                    method_key=method_key,
                    preset=preset,
                    device_arg=device_arg,
                    seed=seed,
                    config_path=resolved_config_path,
                    output_root=output_root_value,
                    timestamp=suite_timestamp,
                )
                run_dirs.append(run_dir)
            except Exception as exc:
                failures.append({"method_key": method_key, "seed": seed, "error": str(exc)})
                if base_config.runtime.fail_fast:
                    raise

    suite_dir = _create_suite_dir(output_root_value, suite_name, preset)
    _save_suite_manifest(suite_dir, run_dirs, method_keys, preset, failures)
    generate_suite_figures(suite_dir, run_dirs)
    return suite_dir, run_dirs, failures


def find_latest_matching_run(method_key: str, preset: str, output_root: str | Path) -> Path | None:
    return find_latest_run_dir(output_root, method_key, preset)
