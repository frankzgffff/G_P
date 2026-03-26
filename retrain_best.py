from __future__ import annotations

import argparse

from src.workflows import run_retrain_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain the best searched architecture.")
    parser.add_argument("--method", required=True, choices=["ea", "renas", "renas_mo", "renas_am", "renas_moam"])
    parser.add_argument("--preset", required=True, choices=["minimal", "standard"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_dir", default=None)
    args = parser.parse_args()

    run_retrain_suite(
        method_key=args.method,
        preset=args.preset,
        device_arg=args.device,
        config_path=args.config,
        output_root=args.output_root,
        seed_override=args.seed,
        run_dir=args.run_dir,
    )


if __name__ == "__main__":
    main()
