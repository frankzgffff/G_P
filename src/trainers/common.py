"""Shared training and evaluation loops."""

from __future__ import annotations

import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.utils.metrics import AverageMeter, accuracy_top1


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    start_time = time.perf_counter()

    for batch_index, (inputs, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(inputs)
            loss = criterion(logits, targets)

        if is_training:
            loss.backward()
            optimizer.step()

        batch_size = inputs.size(0)
        loss_meter.update(float(loss.item()), batch_size)
        acc_meter.update(accuracy_top1(logits.detach(), targets.detach()), batch_size)

    return {
        "loss": loss_meter.average,
        "accuracy": acc_meter.average,
        "elapsed_time": time.perf_counter() - start_time,
    }
