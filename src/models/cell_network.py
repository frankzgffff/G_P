"""Cell-based CIFAR-10 network used for search and retraining."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.search_space.architecture import CellArchitecture
from src.models.operations import build_operation


class CellBlock(nn.Module):
    def __init__(self, input1: int, op1: str, input2: int, op2: str, channels: int) -> None:
        super().__init__()
        self.input1 = input1
        self.input2 = input2
        self.op1 = build_operation(op1, channels)
        self.op2 = build_operation(op2, channels)

    def forward(self, states: list[Tensor]) -> Tensor:  # type: ignore[override]
        return self.op1(states[self.input1]) + self.op2(states[self.input2])


class SearchCell(nn.Module):
    def __init__(self, architecture: CellArchitecture, channels: int) -> None:
        super().__init__()
        self.preprocess0 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.preprocess1 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.blocks = nn.ModuleList(
            [
                CellBlock(
                    input1=block.input1,
                    op1=block.op1,
                    input2=block.input2,
                    op2=block.op2,
                    channels=channels,
                )
                for block in architecture.blocks
            ]
        )
        self.project = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(channels * architecture.num_blocks, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, s0: Tensor, s1: Tensor) -> Tensor:  # type: ignore[override]
        states = [self.preprocess0(s0), self.preprocess1(s1)]
        for block in self.blocks:
            states.append(block(states))
        combined = torch.cat(states[2:], dim=1)
        return self.project(combined)


class CellBasedNetwork(nn.Module):
    def __init__(
        self,
        architecture: CellArchitecture,
        init_channels: int,
        num_cells: int,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.init_channels = init_channels
        self.num_cells = num_cells
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv2d(3, init_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(init_channels),
        )
        self.cells = nn.ModuleList(
            [SearchCell(architecture=architecture, channels=init_channels) for _ in range(num_cells)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(init_channels, num_classes)

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        s0 = self.stem(x)
        s1 = s0
        for cell in self.cells:
            s0, s1 = s1, cell(s0, s1)
        features = self.pool(s1).flatten(1)
        return self.classifier(features)


@dataclass
class NetworkScale:
    init_channels: int
    num_cells: int


def build_model(architecture: CellArchitecture, scale: NetworkScale, num_classes: int = 10) -> CellBasedNetwork:
    return CellBasedNetwork(
        architecture=architecture,
        init_channels=scale.init_channels,
        num_cells=scale.num_cells,
        num_classes=num_classes,
    )
