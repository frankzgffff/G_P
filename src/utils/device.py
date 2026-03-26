"""Device selection helpers."""

from __future__ import annotations

import torch


def resolve_device(device_arg: str) -> tuple[torch.device, str]:
    normalized = device_arg.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), "cuda"
        return torch.device("cpu"), "cpu"
    if normalized == "cpu":
        return torch.device("cpu"), "cpu"
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested via --device cuda, but no CUDA device is available."
            )
        return torch.device("cuda"), "cuda"
    raise ValueError("Device must be one of: auto, cpu, cuda.")
