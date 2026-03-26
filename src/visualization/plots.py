"""Matplotlib figure generation for runs and suites."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("XDG_CACHE_HOME", str(Path("outputs/.cache").resolve()))
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplconfig").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.io import ensure_dir, load_json, save_json
from src.utils.metrics import safe_float, summarize_mean_std

BASELINE_ORDER = ["EA", "RENAS", "RENAS-MO", "RENAS-MOAM"]
ABLATION_ORDER = ["RENAS", "RENAS-MO", "RENAS-AM", "RENAS-MOAM"]


def _read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv_rows(rows: list[dict[str, Any]], path: str | Path) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _parse_optional_float(value: Any) -> float | None:
    if value in ("", None, "None"):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed


def is_run_dir(path: str | Path) -> bool:
    run_dir = Path(path)
    return (
        (run_dir / "logs" / "search_log.csv").exists()
        or (run_dir / "logs" / "training_log.csv").exists()
        or (run_dir / "summaries" / "summary.json").exists()
    )


def discover_run_dirs(results_dir: str | Path) -> list[Path]:
    root = Path(results_dir)
    manifest_path = root / "suite_manifest.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        return [Path(item) for item in manifest.get("run_dirs", [])]
    if is_run_dir(root):
        return [root]
    discovered = [path.parent.parent for path in root.rglob("summary.json") if path.parent.name == "summaries"]
    unique = sorted({path.resolve() for path in discovered})
    return [Path(path) for path in unique]


def _style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, linestyle="--")


def _load_summary_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary_path = run_dir / "summaries" / "summary.json"
        if summary_path.exists():
            rows.append(load_json(summary_path))
    return rows


def generate_single_run_figures(run_dir: str | Path) -> None:
    run_path = Path(run_dir)
    figure_dir = ensure_dir(run_path / "figures")

    training_rows = _read_csv_rows(run_path / "logs" / "training_log.csv")
    if training_rows:
        epochs = [int(row["epoch"]) for row in training_rows]
        train_acc = [safe_float(row.get("train_acc")) for row in training_rows]
        val_acc = [safe_float(row.get("val_acc")) for row in training_rows]
        train_loss = [safe_float(row.get("train_loss")) for row in training_rows]
        val_loss = [safe_float(row.get("val_loss")) for row in training_rows]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_acc, label="Train Accuracy", linewidth=2.0)
        ax.plot(epochs, val_acc, label="Validation Accuracy", linewidth=2.0)
        _style_axes(ax, "Train/Val Accuracy", "Epoch", "Accuracy (%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "train_val_accuracy_curve.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_loss, label="Train Loss", linewidth=2.0)
        ax.plot(epochs, val_loss, label="Validation Loss", linewidth=2.0)
        _style_axes(ax, "Train/Val Loss", "Epoch", "Loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "train_val_loss_curve.png", dpi=200)
        plt.close(fig)

    search_rows = _read_csv_rows(run_path / "logs" / "search_log.csv")
    successful_rows = [row for row in search_rows if row.get("status") == "ok"]
    if successful_rows:
        index_axis = list(range(1, len(successful_rows) + 1))
        best_fitness = [safe_float(row.get("best_so_far_fitness")) for row in successful_rows]
        best_val_acc = [safe_float(row.get("best_so_far_val_acc")) for row in successful_rows]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(index_axis, best_fitness, linewidth=2.0)
        _style_axes(ax, "Best Search Fitness", "Logged Search Step", "Best Fitness")
        fig.tight_layout()
        fig.savefig(figure_dir / "search_best_fitness_curve.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(index_axis, best_val_acc, linewidth=2.0, color="#d95f02")
        _style_axes(ax, "Best Search Val Accuracy", "Logged Search Step", "Best Val Accuracy (%)")
        fig.tight_layout()
        fig.savefig(figure_dir / "search_best_val_acc_curve.png", dpi=200)
        plt.close(fig)

        search_only_rows = [row for row in successful_rows if row.get("phase") == "search"]
        if search_only_rows:
            iterations = [int(row["iteration"]) for row in search_only_rows]
            diversities = [safe_float(row.get("population_diversity")) for row in search_only_rows]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(iterations, diversities, linewidth=2.0, color="#1b9e77")
            _style_axes(ax, "Population Diversity", "Iteration", "Normalized Hamming Diversity")
            fig.tight_layout()
            fig.savefig(figure_dir / "search_diversity_curve.png", dpi=200)
            plt.close(fig)

    archive_path = run_path / "architectures" / "search_archive.json"
    if archive_path.exists():
        archive_rows = load_json(archive_path)
        valid_archive = [row for row in archive_rows if row.get("status") == "ok"]
        if valid_archive:
            params = np.asarray([safe_float(row.get("params")) / 1e6 for row in valid_archive])
            flops = np.asarray([safe_float(row.get("flops")) / 1e6 for row in valid_archive])
            val_acc = np.asarray([safe_float(row.get("val_acc")) for row in valid_archive])

            fig, ax = plt.subplots(figsize=(8, 6))
            scatter = ax.scatter(params, flops, c=val_acc, cmap="viridis", alpha=0.8)
            _style_axes(ax, "Params/FLOPs/Accuracy", "Params (Millions)", "FLOPs (Millions)")
            colorbar = fig.colorbar(scatter, ax=ax)
            colorbar.set_label("Validation Accuracy (%)")
            fig.tight_layout()
            fig.savefig(figure_dir / "params_flops_accuracy_scatter.png", dpi=200)
            plt.close(fig)


def _aggregate_summary_rows(summary_rows: list[dict[str, Any]], method_order: list[str]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        final_test_acc = _parse_optional_float(row.get("final_test_acc"))
        if final_test_acc is None:
            continue
        grouped.setdefault(str(row["method"]), []).append(row)

    aggregated_rows: list[dict[str, Any]] = []
    for method in method_order:
        method_rows = grouped.get(method, [])
        if not method_rows:
            continue
        test_mean, test_std = summarize_mean_std(
            _parse_optional_float(row.get("final_test_acc")) or 0.0 for row in method_rows
        )
        params_mean, params_std = summarize_mean_std(
            _parse_optional_float(row.get("params")) or 0.0 for row in method_rows
        )
        flops_mean, flops_std = summarize_mean_std(
            _parse_optional_float(row.get("flops")) or 0.0 for row in method_rows
        )
        search_time_mean, search_time_std = summarize_mean_std(
            _parse_optional_float(row.get("search_time")) or 0.0 for row in method_rows
        )
        aggregated_rows.append(
            {
                "method": method,
                "num_runs": len(method_rows),
                "final_test_acc_mean": test_mean,
                "final_test_acc_std": test_std,
                "params_mean": params_mean,
                "params_std": params_std,
                "flops_mean": flops_mean,
                "flops_std": flops_std,
                "search_time_mean": search_time_mean,
                "search_time_std": search_time_std,
            }
        )
    return aggregated_rows


def _plot_comparison(aggregated_rows: list[dict[str, Any]], output_path: str | Path, title: str) -> None:
    if not aggregated_rows:
        return
    methods = [row["method"] for row in aggregated_rows]
    x_axis = np.arange(len(methods))

    metrics = [
        ("final_test_acc_mean", "final_test_acc_std", "Final Test Acc (%)", 1.0),
        ("params_mean", "params_std", "Params (Millions)", 1e6),
        ("flops_mean", "flops_std", "FLOPs (Millions)", 1e6),
        ("search_time_mean", "search_time_std", "Search Time (Minutes)", 60.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(title)
    for ax, (mean_key, std_key, ylabel, divisor) in zip(axes.flat, metrics, strict=True):
        means = [row[mean_key] / divisor for row in aggregated_rows]
        stds = [row[std_key] / divisor for row in aggregated_rows]
        ax.bar(x_axis, means, yerr=stds, capsize=5, color=["#4c78a8", "#f58518", "#54a24b", "#e45756"][: len(methods)])
        ax.set_xticks(x_axis, methods, rotation=15)
        _style_axes(ax, ylabel, "Method", ylabel)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_mean_std(summary_rows: list[dict[str, Any]], output_path: str | Path) -> None:
    valid_rows = [row for row in summary_rows if _parse_optional_float(row.get("final_test_acc")) is not None]
    if not valid_rows:
        return
    methods = sorted({str(row["method"]) for row in valid_rows})
    aggregated_rows = _aggregate_summary_rows(valid_rows, methods)
    if not aggregated_rows:
        return
    means = [row["final_test_acc_mean"] for row in aggregated_rows]
    stds = [row["final_test_acc_std"] for row in aggregated_rows]
    x_axis = np.arange(len(aggregated_rows))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x_axis, means, yerr=stds, capsize=6, color="#4c78a8")
    ax.set_xticks(x_axis, methods, rotation=15)
    _style_axes(ax, "Mean/Std Final Test Accuracy", "Method", "Final Test Accuracy (%)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def generate_suite_figures(results_dir: str | Path, run_dirs: list[str | Path] | None = None) -> None:
    results_path = Path(results_dir)
    figure_dir = ensure_dir(results_path / "figures")
    summary_dir = ensure_dir(results_path / "summaries")

    resolved_run_dirs = [Path(item) for item in run_dirs] if run_dirs is not None else discover_run_dirs(results_path)
    resolved_run_dirs = [run_dir for run_dir in resolved_run_dirs if run_dir.exists()]
    if not resolved_run_dirs:
        return

    for run_dir in resolved_run_dirs:
        generate_single_run_figures(run_dir)

    summary_rows = _load_summary_rows(resolved_run_dirs)
    if not summary_rows:
        return

    save_json(summary_rows, summary_dir / "all_runs_summary.json")
    _write_csv_rows(summary_rows, summary_dir / "all_runs_summary.csv")

    grouped_by_preset: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        grouped_by_preset.setdefault(str(row.get("preset", "unknown")), []).append(row)

    multiple_presets = len(grouped_by_preset) > 1
    for preset, preset_rows in grouped_by_preset.items():
        suffix = f"_{preset}" if multiple_presets else ""
        _plot_mean_std(preset_rows, figure_dir / f"mean_std_comparison{suffix}.png")

        available_methods = {str(row["method"]) for row in preset_rows}
        if set(BASELINE_ORDER).issubset(available_methods):
            baseline_rows = _aggregate_summary_rows(preset_rows, BASELINE_ORDER)
            _write_csv_rows(baseline_rows, summary_dir / f"baseline_comparison{suffix}.csv")
            _plot_comparison(
                baseline_rows,
                figure_dir / f"baseline_comparison{suffix}.png",
                title=f"Baseline Comparison ({preset})",
            )
        if set(ABLATION_ORDER).issubset(available_methods):
            ablation_rows = _aggregate_summary_rows(preset_rows, ABLATION_ORDER)
            _write_csv_rows(ablation_rows, summary_dir / f"ablation_comparison{suffix}.csv")
            _plot_comparison(
                ablation_rows,
                figure_dir / f"ablation_comparison{suffix}.png",
                title=f"Ablation Comparison ({preset})",
            )
