"""Search-time candidate evaluation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import nn

from src.config import ExperimentConfig
from src.data.cifar10 import CIFAR10DataModule
from src.models.cell_network import NetworkScale, build_model
from src.search_space.architecture import CellArchitecture
from src.trainers.common import run_epoch
from src.utils.flops import estimate_model_flops
from src.utils.inheritance import inherit_compatible_parameters
from src.utils.metrics import count_parameters


@dataclass
class EvaluationOutput:
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    params: float
    flops: float
    state_dict: dict[str, torch.Tensor]
    inheritance_report: dict[str, int]


class CandidateEvaluator:
    def __init__(
        self,
        config: ExperimentConfig,
        data_module: CIFAR10DataModule,
        device: torch.device,
        logger: logging.Logger,
    ) -> None:
        self.config = config
        self.device = device
        self.logger = logger
        self.loaders = data_module.get_search_loaders(config.search)
        self.scale = NetworkScale(
            init_channels=config.search.init_channels,
            num_cells=config.search.num_cells,
        )

    def evaluate(
        self,
        architecture: CellArchitecture,
        parent_state_dict: dict[str, torch.Tensor] | None = None,
        epochs_override: int | None = None,
    ) -> EvaluationOutput:
        model = build_model(
            architecture=architecture,
            scale=self.scale,
            num_classes=self.config.dataset.num_classes,
        ).to(self.device)

        inheritance_report = {"matched": 0, "total": len(model.state_dict())}
        if parent_state_dict and self.config.search.allow_parameter_inheritance:
            inheritance_report = inherit_compatible_parameters(model, parent_state_dict)

        epochs = (
            epochs_override
            if epochs_override is not None
            else self.config.search.child_finetune_epochs
            if parent_state_dict is not None
            else self.config.search.eval_epochs
        )

        criterion = nn.CrossEntropyLoss(label_smoothing=self.config.search.label_smoothing)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.config.search.learning_rate,
            momentum=self.config.search.momentum,
            weight_decay=self.config.search.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=0.0,
        )

        last_train_metrics = {"loss": 0.0, "accuracy": 0.0}
        last_val_metrics = {"loss": 0.0, "accuracy": 0.0}
        for _ in range(epochs):
            last_train_metrics = run_epoch(
                model=model,
                loader=self.loaders.train,
                criterion=criterion,
                optimizer=optimizer,
                device=self.device,
                max_batches=self.config.search.max_train_batches_per_epoch,
            )
            last_val_metrics = run_epoch(
                model=model,
                loader=self.loaders.val,
                criterion=criterion,
                optimizer=None,
                device=self.device,
                max_batches=self.config.search.max_val_batches,
            )
            scheduler.step()

        params = float(count_parameters(model))
        try:
            flops = float(estimate_model_flops(model=model, device=self.device))
        except Exception as exc:
            flops = params * 2.0
            self.logger.warning(
                "FLOPs estimation failed for architecture %s: %s. Using fallback %.2f.",
                architecture.arch_id,
                exc,
                flops,
            )

        state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return EvaluationOutput(
            train_loss=last_train_metrics["loss"],
            train_acc=last_train_metrics["accuracy"],
            val_loss=last_val_metrics["loss"],
            val_acc=last_val_metrics["accuracy"],
            params=params,
            flops=flops,
            state_dict=state_dict,
            inheritance_report=inheritance_report,
        )
