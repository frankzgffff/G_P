"""Search-time data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from src.search_space.architecture import CellArchitecture


@dataclass
class CandidateRecord:
    architecture: CellArchitecture
    val_acc: float
    val_loss: float
    params: float
    flops: float
    fitness: float
    train_acc: float = 0.0
    train_loss: float = 0.0
    acc_norm: float = 0.0
    param_norm: float = 0.0
    flops_norm: float = 0.0
    state_dict: dict[str, torch.Tensor] | None = None
    parent_id: str = ""
    iteration: int = -1
    mutations: list[dict[str, Any]] = field(default_factory=list)
    reward: float = 0.0
    controller_loss: float = 0.0
    phase: str = "search"
    status: str = "ok"
    error_message: str = ""

    @property
    def arch_id(self) -> str:
        return self.architecture.arch_id

    def clone_without_state(self) -> "CandidateRecord":
        return CandidateRecord(
            architecture=self.architecture,
            val_acc=self.val_acc,
            val_loss=self.val_loss,
            params=self.params,
            flops=self.flops,
            fitness=self.fitness,
            train_acc=self.train_acc,
            train_loss=self.train_loss,
            acc_norm=self.acc_norm,
            param_norm=self.param_norm,
            flops_norm=self.flops_norm,
            state_dict=None,
            parent_id=self.parent_id,
            iteration=self.iteration,
            mutations=list(self.mutations),
            reward=self.reward,
            controller_loss=self.controller_loss,
            phase=self.phase,
            status=self.status,
            error_message=self.error_message,
        )

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "arch_id": self.arch_id,
            "fitness": self.fitness,
            "val_acc": self.val_acc,
            "val_loss": self.val_loss,
            "params": self.params,
            "flops": self.flops,
            "acc_norm": self.acc_norm,
            "param_norm": self.param_norm,
            "flops_norm": self.flops_norm,
            "train_acc": self.train_acc,
            "train_loss": self.train_loss,
            "parent_id": self.parent_id,
            "iteration": self.iteration,
            "mutations": self.mutations,
            "phase": self.phase,
            "status": self.status,
            "error_message": self.error_message,
            "architecture": self.architecture.to_dict(),
        }


@dataclass
class SearchResult:
    best_candidate: CandidateRecord
    top_candidates: list[CandidateRecord]
    search_time: float
    best_checkpoint_path: str
    best_architecture_path: str
    candidates_path: str
    archive_path: str
