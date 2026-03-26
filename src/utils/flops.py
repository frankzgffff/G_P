"""Approximate FLOPs estimation with forward hooks."""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn


def estimate_model_flops(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
    device: torch.device | str = "cpu",
) -> int:
    flops = 0
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def conv_hook(module: nn.Conv2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        batch_size, out_channels, out_h, out_w = output.shape
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
        bias_ops = 1 if module.bias is not None else 0
        flops += int(batch_size * out_channels * out_h * out_w * (kernel_ops * 2 + bias_ops))

    def linear_hook(module: nn.Linear, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        batch_size = output.shape[0] if output.ndim > 1 else 1
        flops += int(batch_size * module.out_features * (module.in_features * 2))

    def batchnorm_hook(module: nn.BatchNorm2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        flops += int(output.numel() * 2)

    def pooling_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal flops
        if not hasattr(module, "kernel_size"):
            return
        kernel = module.kernel_size
        if isinstance(kernel, tuple):
            kernel_h, kernel_w = kernel
        else:
            kernel_h = kernel_w = int(kernel)
        flops += int(output.numel() * kernel_h * kernel_w)

    hook_map: list[tuple[type[nn.Module], Callable[..., None]]] = [
        (nn.Conv2d, conv_hook),
        (nn.Linear, linear_hook),
        (nn.BatchNorm2d, batchnorm_hook),
        (nn.AvgPool2d, pooling_hook),
        (nn.MaxPool2d, pooling_hook),
        (nn.AdaptiveAvgPool2d, lambda module, inputs, output: None),
    ]

    try:
        was_training = model.training
        model.eval()
        for module in model.modules():
            for module_type, hook in hook_map:
                if isinstance(module, module_type):
                    handles.append(module.register_forward_hook(hook))
                    break

        with torch.no_grad():
            dummy = torch.randn(*input_shape, device=device)
            model = model.to(device)
            model(dummy)
        if was_training:
            model.train()
    finally:
        for handle in handles:
            handle.remove()
    return flops
