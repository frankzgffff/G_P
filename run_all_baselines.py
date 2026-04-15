from __future__ import annotations

import argparse

from src.workflows import run_method_group


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all thesis comparison methods.")
    parser.add_argument("--preset", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_method_group(
        method_keys=["ea", "renas", "renas_mo", "renas_am", "renas_moam"],
        preset=args.preset,
        device_arg=args.device,
        suite_name="comparison",
        config_path=args.config,
        output_root=args.output_root,
        seed_override=args.seed,
    )


if __name__ == "__main__":
    main()
