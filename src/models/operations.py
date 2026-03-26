"""Primitive operations used inside searched cells."""

from __future__ import annotations

from torch import nn


class Identity(nn.Module):
    def forward(self, x):  # type: ignore[override]
        return x


class SepConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int, padding: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):  # type: ignore[override]
        return self.net(x)


class PoolBN(nn.Module):
    def __init__(self, mode: str, channels: int) -> None:
        super().__init__()
        if mode == "avg":
            pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1, count_include_pad=False)
        elif mode == "max":
            pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        else:
            raise ValueError(f"Unsupported pool mode: {mode}")
        self.net = nn.Sequential(pool, nn.BatchNorm2d(channels))

    def forward(self, x):  # type: ignore[override]
        return self.net(x)


def build_operation(name: str, channels: int) -> nn.Module:
    if name == "sep_conv_3x3":
        return SepConv(channels, kernel_size=3, padding=1)
    if name == "sep_conv_5x5":
        return SepConv(channels, kernel_size=5, padding=2)
    if name == "sep_conv_7x7":
        return SepConv(channels, kernel_size=7, padding=3)
    if name == "avg_pool_3x3":
        return PoolBN("avg", channels)
    if name == "max_pool_3x3":
        return PoolBN("max", channels)
    if name == "identity":
        return Identity()
    raise ValueError(f"Unsupported operation: {name}")
