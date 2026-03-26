from __future__ import annotations

import argparse

from src.visualization.plots import generate_suite_figures, generate_single_run_figures, is_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis-ready figures from experiment outputs.")
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()

    if is_run_dir(args.results_dir):
        generate_single_run_figures(args.results_dir)
    generate_suite_figures(args.results_dir)


if __name__ == "__main__":
    main()
