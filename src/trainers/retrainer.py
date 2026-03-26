"""Final architecture retraining pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from src.config import ExperimentConfig
from src.data.cifar10 import CIFAR10DataModule
from src.models.cell_network import NetworkScale, build_model
from src.search_space.architecture import CellArchitecture
from src.trainers.common import run_epoch
from src.utils.flops import estimate_model_flops
from src.utils.logging_utils import CSVLogger
from src.utils.metrics import count_parameters


@dataclass
class RetrainResult:
    best_val_acc: float
    final_test_acc: float
    params: float
    flops: float
    retrain_time: float
    checkpoint_path: str


class Retrainer:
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
        self.loaders = data_module.get_retrain_loaders(config.retrain)
        self.scale = NetworkScale(
            init_channels=config.retrain.init_channels,
            num_cells=config.retrain.num_cells,
        )

    def retrain(
        self,
        architecture: CellArchitecture,
        run_id: str,
        method: str,
        seed: int,
        training_logger: CSVLogger,
        checkpoint_path: str | Path,
    ) -> RetrainResult:
        model = build_model(
            architecture=architecture,
            scale=self.scale,
            num_classes=self.config.dataset.num_classes,
        ).to(self.device)
        criterion = nn.CrossEntropyLoss(label_smoothing=self.config.retrain.label_smoothing)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.config.retrain.learning_rate,
            momentum=self.config.retrain.momentum,
            weight_decay=self.config.retrain.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.config.retrain.epochs),
            eta_min=self.config.retrain.min_learning_rate,
        )

        start_time = time.perf_counter()
        best_val_acc = -1.0
        best_test_acc = 0.0
        best_state_dict: dict[str, torch.Tensor] | None = None
        checkpoint = Path(checkpoint_path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.config.retrain.epochs + 1):
            train_metrics = run_epoch(
                model=model,
                loader=self.loaders.train,
                criterion=criterion,
                optimizer=optimizer,
                device=self.device,
                max_batches=self.config.retrain.max_train_batches_per_epoch,
            )
            val_metrics = run_epoch(
                model=model,
                loader=self.loaders.val,
                criterion=criterion,
                optimizer=None,
                device=self.device,
                max_batches=self.config.retrain.max_val_batches,
            )
            test_metrics = run_epoch(
                model=model,
                loader=self.loaders.test,
                criterion=criterion,
                optimizer=None,
                device=self.device,
                max_batches=self.config.retrain.max_test_batches,
            )

            learning_rate = float(optimizer.param_groups[0]["lr"])
            training_logger.log(
                {
                    "run_id": run_id,
                    "method": method,
                    "seed": seed,
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_acc": train_metrics["accuracy"],
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["accuracy"],
                    "test_acc_if_available": test_metrics["accuracy"],
                    "learning_rate": learning_rate,
                    "elapsed_time": time.perf_counter() - start_time,
                }
            )

            if val_metrics["accuracy"] >= best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_test_acc = test_metrics["accuracy"]
                best_state_dict = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                torch.save(
                    {
                        "state_dict": best_state_dict,
                        "architecture": architecture.to_dict(),
                        "best_val_acc": best_val_acc,
                        "final_test_acc": best_test_acc,
                        "method": method,
                        "seed": seed,
                    },
                    checkpoint,
                )

            scheduler.step()

        if best_state_dict is None:
            best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(
                {
                    "state_dict": best_state_dict,
                    "architecture": architecture.to_dict(),
                    "best_val_acc": best_val_acc,
                    "final_test_acc": best_test_acc,
                    "method": method,
                    "seed": seed,
                },
                checkpoint,
            )

        model.load_state_dict(best_state_dict)
        params = float(count_parameters(model))
        try:
            flops = float(estimate_model_flops(model=model, device=self.device))
        except Exception as exc:
            flops = params * 2.0
            self.logger.warning(
                "FLOPs estimation failed during retraining for architecture %s: %s. Using fallback %.2f.",
                architecture.arch_id,
                exc,
                flops,
            )

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return RetrainResult(
            best_val_acc=best_val_acc,
            final_test_acc=best_test_acc,
            params=params,
            flops=flops,
            retrain_time=time.perf_counter() - start_time,
            checkpoint_path=str(checkpoint),
        )
