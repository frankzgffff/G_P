"""Matplotlib figure generation for runs and suites."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp/renas_plot_cache").resolve()))
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp/renas_mplconfig").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.io import ensure_dir, load_json, save_json
from src.utils.metrics import safe_float, summarize_mean_std

FULL_ORDER = ["EA", "RENAS", "RENAS-MO", "RENAS-AM", "RENAS-MOAM"]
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


def _summary_json_path(run_dir: Path) -> Path:
    structured = run_dir / "summary.json"
    if structured.exists():
        return structured
    return run_dir / "summaries" / "summary.json"


def _summary_csv_path(run_dir: Path) -> Path:
    structured = run_dir / "summary.csv"
    if structured.exists():
        return structured
    return run_dir / "summaries" / "summary.csv"


def _search_log_path(run_dir: Path) -> Path:
    structured = run_dir / "search" / "search_log.csv"
    if structured.exists():
        return structured
    return run_dir / "logs" / "search_log.csv"


def _training_log_path(run_dir: Path) -> Path:
    structured = run_dir / "retrain" / "training_log.csv"
    if structured.exists():
        return structured
    return run_dir / "logs" / "training_log.csv"


def _search_archive_path(run_dir: Path) -> Path:
    structured = run_dir / "search" / "search_archive.json"
    if structured.exists():
        return structured
    return run_dir / "architectures" / "search_archive.json"


def _single_run_plot_dir(run_dir: Path) -> Path:
    if (run_dir / "plots").exists() or (run_dir / "search").exists():
        return ensure_dir(run_dir / "plots")
    return ensure_dir(run_dir / "figures")


def _suite_output_dirs(results_path: Path) -> tuple[Path, Path, Path]:
    aggregate_dir = results_path / "aggregate"
    if aggregate_dir.exists():
        plots_dir = ensure_dir(aggregate_dir / "plots")
        tables_dir = ensure_dir(aggregate_dir / "tables")
        return aggregate_dir, plots_dir, tables_dir

    figure_dir = ensure_dir(results_path / "figures")
    summary_dir = ensure_dir(results_path / "summaries")
    return summary_dir, figure_dir, summary_dir


def is_run_dir(path: str | Path) -> bool:
    run_dir = Path(path)
    return (
        (run_dir / "search" / "search_log.csv").exists()
        or (run_dir / "retrain" / "training_log.csv").exists()
        or (run_dir / "summary.json").exists()
        or (run_dir / "summary.csv").exists()
        or (run_dir / "logs" / "search_log.csv").exists()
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

    discovered: set[Path] = set()
    for path in root.rglob("summary.json"):
        parent = path.parent
        if parent.name.startswith("seed_") or (parent / "search").exists():
            discovered.add(parent.resolve())
        elif parent.name == "summaries":
            discovered.add(parent.parent.resolve())

    if not discovered:
        for path in root.rglob("summary.csv"):
            parent = path.parent
            if parent.name.startswith("seed_") or (parent / "search").exists():
                discovered.add(parent.resolve())

    unique = sorted(discovered)
    return [Path(path) for path in unique]


def _style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, linestyle="--")


def _load_summary_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary_json = _summary_json_path(run_dir)
        if summary_json.exists():
            rows.append(load_json(summary_json))
            continue

        summary_csv = _summary_csv_path(run_dir)
        csv_rows = _read_csv_rows(summary_csv)
        if csv_rows:
            rows.append(csv_rows[0])
    return rows


def generate_single_run_figures(run_dir: str | Path) -> None:
    run_path = Path(run_dir)
    figure_dir = _single_run_plot_dir(run_path)

    training_rows = _read_csv_rows(_training_log_path(run_path))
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

    search_rows = _read_csv_rows(_search_log_path(run_path))
    successful_rows = [row for row in search_rows if row.get("status") == "ok"]
    if successful_rows:
        search_only_rows = [row for row in successful_rows if row.get("phase") == "search"]
        convergence_rows = search_only_rows or successful_rows
        x_axis = [int(row.get("iteration", index + 1)) for index, row in enumerate(convergence_rows)]
        best_fitness = [safe_float(row.get("best_so_far_fitness")) for row in convergence_rows]
        best_val_acc = [safe_float(row.get("best_so_far_val_acc")) for row in convergence_rows]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x_axis, best_fitness, linewidth=2.0)
        _style_axes(ax, "Best Search Fitness", "Iteration", "Best Fitness")
        fig.tight_layout()
        fig.savefig(figure_dir / "search_best_fitness_curve.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x_axis, best_val_acc, linewidth=2.0, color="#d95f02")
        _style_axes(ax, "Best Search Val Accuracy", "Iteration", "Best Val Accuracy (%)")
        fig.tight_layout()
        fig.savefig(figure_dir / "search_best_val_acc_curve.png", dpi=200)
        plt.close(fig)

        if search_only_rows:
            iterations = [int(row["iteration"]) for row in search_only_rows]
            diversities = [safe_float(row.get("population_diversity")) for row in search_only_rows]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(iterations, diversities, linewidth=2.0, color="#1b9e77")
            _style_axes(ax, "Population Diversity", "Iteration", "Normalized Hamming Diversity")
            fig.tight_layout()
            fig.savefig(figure_dir / "search_diversity_curve.png", dpi=200)
            plt.close(fig)

            mutation_rates = [safe_float(row.get("mutation_rate")) for row in search_only_rows]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(iterations, mutation_rates, linewidth=2.0, color="#7570b3")
            _style_axes(ax, "Mutation Rate", "Iteration", "Mutation Rate")
            fig.tight_layout()
            fig.savefig(figure_dir / "search_mutation_rate_curve.png", dpi=200)
            plt.close(fig)

    archive_path = _search_archive_path(run_path)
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


def _order_methods(methods: list[str]) -> list[str]:
    ranking = {method: index for index, method in enumerate(FULL_ORDER)}
    return sorted(methods, key=lambda method: ranking.get(method, len(FULL_ORDER)))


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
        retrain_time_mean, retrain_time_std = summarize_mean_std(
            _parse_optional_float(row.get("retrain_time")) or 0.0 for row in method_rows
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
                "retrain_time_mean": retrain_time_mean,
                "retrain_time_std": retrain_time_std,
            }
        )
    return aggregated_rows


def _format_mean_std(mean_value: float, std_value: float, decimals: int = 2, scale: float = 1.0) -> str:
    mean = mean_value / scale
    std = std_value / scale
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def _build_pretty_table_rows(aggregated_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in aggregated_rows:
        rows.append(
            {
                "method": row["method"],
                "num_runs": row["num_runs"],
                "test_accuracy_mean_std": _format_mean_std(
                    row["final_test_acc_mean"],
                    row["final_test_acc_std"],
                ),
                "params_mean_std_m": _format_mean_std(
                    row["params_mean"],
                    row["params_std"],
                    decimals=3,
                    scale=1e6,
                ),
                "flops_mean_std_m": _format_mean_std(
                    row["flops_mean"],
                    row["flops_std"],
                    decimals=3,
                    scale=1e6,
                ),
                "search_time_mean_std_min": _format_mean_std(
                    row["search_time_mean"],
                    row["search_time_std"],
                    decimals=2,
                    scale=60.0,
                ),
                "retrain_time_mean_std_min": _format_mean_std(
                    row["retrain_time_mean"],
                    row["retrain_time_std"],
                    decimals=2,
                    scale=60.0,
                ),
            }
        )
    return rows


def _plot_comparison(aggregated_rows: list[dict[str, Any]], output_path: str | Path, title: str) -> None:
    if not aggregated_rows:
        return
    methods = [row["method"] for row in aggregated_rows]
    x_axis = np.arange(len(methods))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"]

    metrics = [
        ("final_test_acc_mean", "final_test_acc_std", "Final Test Acc (%)", 1.0),
        ("params_mean", "params_std", "Params (Millions)", 1e6),
        ("flops_mean", "flops_std", "FLOPs (Millions)", 1e6),
        ("search_time_mean", "search_time_std", "Search Time (Minutes)", 60.0),
        ("retrain_time_mean", "retrain_time_std", "Retrain Time (Minutes)", 60.0),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    fig.suptitle(title)
    axes_list = list(axes.flat)
    for ax, (mean_key, std_key, ylabel, divisor) in zip(axes_list, metrics):
        means = [row[mean_key] / divisor for row in aggregated_rows]
        stds = [row[std_key] / divisor for row in aggregated_rows]
        ax.bar(x_axis, means, yerr=stds, capsize=5, color=colors[: len(methods)])
        ax.set_xticks(x_axis, methods, rotation=15)
        _style_axes(ax, ylabel, "Method", ylabel)
    for ax in axes_list[len(metrics) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_mean_std(summary_rows: list[dict[str, Any]], output_path: str | Path) -> None:
    valid_rows = [row for row in summary_rows if _parse_optional_float(row.get("final_test_acc")) is not None]
    if not valid_rows:
        return
    methods = _order_methods(list({str(row["method"]) for row in valid_rows}))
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
    if run_dirs is None and is_run_dir(results_path):
        return

    aggregate_dir, figure_dir, tables_dir = _suite_output_dirs(results_path)

    resolved_run_dirs = [Path(item) for item in run_dirs] if run_dirs is not None else discover_run_dirs(results_path)
    resolved_run_dirs = [run_dir for run_dir in resolved_run_dirs if run_dir.exists()]
    if not resolved_run_dirs:
        return

    for run_dir in resolved_run_dirs:
        generate_single_run_figures(run_dir)

    summary_rows = _load_summary_rows(resolved_run_dirs)
    if not summary_rows:
        return

    save_json(summary_rows, aggregate_dir / "all_runs_summary.json")
    _write_csv_rows(summary_rows, aggregate_dir / "all_results.csv")

    grouped_by_preset: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        grouped_by_preset.setdefault(str(row.get("preset", "unknown")), []).append(row)

    multiple_presets = len(grouped_by_preset) > 1
    for preset, preset_rows in grouped_by_preset.items():
        suffix = f"_{preset}" if multiple_presets else ""
        ordered_methods = _order_methods(list({str(row["method"]) for row in preset_rows}))
        aggregated_rows = _aggregate_summary_rows(preset_rows, ordered_methods)
        pretty_rows = _build_pretty_table_rows(aggregated_rows)

        _write_csv_rows(aggregated_rows, aggregate_dir / f"summary_by_method{suffix}.csv")
        if not suffix:
            _write_csv_rows(aggregated_rows, aggregate_dir / "summary_by_method.csv")
        _write_csv_rows(aggregated_rows, tables_dir / f"table_mean_std{suffix}.csv")
        if not suffix:
            _write_csv_rows(aggregated_rows, tables_dir / "table_mean_std.csv")
        _write_csv_rows(pretty_rows, tables_dir / f"table_pretty_for_thesis{suffix}.csv")
        if not suffix:
            _write_csv_rows(pretty_rows, tables_dir / "table_pretty_for_thesis.csv")

        _plot_mean_std(preset_rows, figure_dir / f"mean_std_comparison{suffix}.png")
        _plot_comparison(
            aggregated_rows,
            figure_dir / f"all_methods_comparison{suffix}.png",
            title=f"Method Comparison ({preset})",
        )

        available_methods = {str(row["method"]) for row in preset_rows}
        if set(BASELINE_ORDER).issubset(available_methods):
            baseline_rows = _aggregate_summary_rows(preset_rows, BASELINE_ORDER)
            _write_csv_rows(baseline_rows, tables_dir / f"baseline_comparison{suffix}.csv")
            _plot_comparison(
                baseline_rows,
                figure_dir / f"baseline_comparison{suffix}.png",
                title=f"Baseline Comparison ({preset})",
            )
        if set(ABLATION_ORDER).issubset(available_methods):
            ablation_rows = _aggregate_summary_rows(preset_rows, ABLATION_ORDER)
            _write_csv_rows(ablation_rows, tables_dir / f"ablation_comparison{suffix}.csv")
            _plot_comparison(
                ablation_rows,
                figure_dir / f"ablation_comparison{suffix}.png",
                title=f"Ablation Comparison ({preset})",
            )
