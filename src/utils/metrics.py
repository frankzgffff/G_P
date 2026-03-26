"""Metric and fitness utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass
class AverageMeter:
    value: float = 0.0
    total: float = 0.0
    count: int = 0

    @property
    def average(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count

    def update(self, value: float, n: int = 1) -> None:
        self.value = value
        self.total += value * n
        self.count += n


def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    correct = (predictions == targets).float().mean()
    return float(correct.item() * 100.0)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def safe_float(value: float | int | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def min_max_normalize(value: float, minimum: float, maximum: float) -> float:
    if maximum - minimum <= 1e-12:
        return 0.5
    return (value - minimum) / (maximum - minimum)


def summarize_mean_std(values: Iterable[float]) -> tuple[float, float]:
    materialized = [float(item) for item in values]
    if not materialized:
        return 0.0, 0.0
    tensor = torch.tensor(materialized, dtype=torch.float32)
    mean = float(tensor.mean().item())
    std = float(tensor.std(unbiased=False).item()) if tensor.numel() > 1 else 0.0
    return mean, std
