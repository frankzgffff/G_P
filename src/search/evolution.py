"""Regularized evolutionary search with optional controller and multi-objective fitness."""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path

import torch

from src.config import ExperimentConfig, MethodSpec
from src.controllers.policy_controller import ControllerAgent
from src.search.types import CandidateRecord, SearchResult
from src.search_space.architecture import CellArchitecture
from src.search_space.mutation import (
    MutationRecord,
    apply_random_mutations,
    num_mutations_from_rate,
    population_diversity,
)
from src.trainers.candidate_evaluator import CandidateEvaluator
from src.utils.io import save_json
from src.utils.logging_utils import CSVLogger
from src.utils.metrics import min_max_normalize


class RegularizedEvolutionSearcher:
    def __init__(
        self,
        config: ExperimentConfig,
        method_spec: MethodSpec,
        evaluator: CandidateEvaluator,
        device: torch.device,
        logger: logging.Logger,
        search_logger: CSVLogger,
        run_id: str,
        method: str,
        seed: int,
        checkpoint_dir: str | Path,
        architecture_dir: str | Path,
    ) -> None:
        self.config = config
        self.method_spec = method_spec
        self.evaluator = evaluator
        self.device = device
        self.logger = logger
        self.search_logger = search_logger
        self.run_id = run_id
        self.method = method
        self.seed = seed
        self.checkpoint_dir = Path(checkpoint_dir)
        self.architecture_dir = Path(architecture_dir)
        self.rng = random.Random(seed)
        self.controller = (
            ControllerAgent(
                num_blocks=config.search.num_blocks_per_cell,
                config=config.controller,
                device=device,
            )
            if method_spec.use_controller
            else None
        )
        self.best_checkpoint_path = self.checkpoint_dir / "best_search_model.pt"

    def _refresh_fitness(
        self,
        history: list[CandidateRecord],
        population: list[CandidateRecord],
        pending: CandidateRecord | None = None,
    ) -> None:
        candidates = [candidate for candidate in history if candidate.status == "ok"]
        if not candidates:
            return

        acc_values = [candidate.val_acc for candidate in candidates]
        param_values = [candidate.params for candidate in candidates]
        flop_values = [candidate.flops for candidate in candidates]

        acc_min, acc_max = min(acc_values), max(acc_values)
        param_min, param_max = min(param_values), max(param_values)
        flop_min, flop_max = min(flop_values), max(flop_values)

        def assign(candidate: CandidateRecord) -> None:
            if candidate.status != "ok":
                candidate.fitness = -1e9
                return
            candidate.acc_norm = min_max_normalize(candidate.val_acc, acc_min, acc_max)
            candidate.param_norm = min_max_normalize(candidate.params, param_min, param_max)
            candidate.flops_norm = min_max_normalize(candidate.flops, flop_min, flop_max)
            if self.method_spec.use_multi_objective:
                candidate.fitness = (
                    self.config.multi_objective.weight_accuracy * candidate.acc_norm
                    + self.config.multi_objective.weight_params * (1.0 - candidate.param_norm)
                    + self.config.multi_objective.weight_flops * (1.0 - candidate.flops_norm)
                )
            else:
                candidate.fitness = candidate.val_acc

        for candidate in history:
            assign(candidate)
        for candidate in population:
            assign(candidate)
        if pending is not None:
            assign(pending)

    def _best_from_history(self, history: list[CandidateRecord]) -> CandidateRecord:
        valid = [candidate for candidate in history if candidate.status == "ok"]
        return max(valid, key=lambda candidate: candidate.fitness)

    def _top_k_from_history(self, history: list[CandidateRecord]) -> list[CandidateRecord]:
        deduplicated: dict[str, CandidateRecord] = {}
        for candidate in history:
            if candidate.status != "ok":
                continue
            existing = deduplicated.get(candidate.arch_id)
            if existing is None or candidate.fitness > existing.fitness:
                deduplicated[candidate.arch_id] = candidate
        ranked = sorted(deduplicated.values(), key=lambda candidate: candidate.fitness, reverse=True)
        limit = min(self.config.runtime.save_top_k, self.config.search.top_k_candidates)
        return ranked[:limit]

    def _mutation_rate(self, progress: float, diversity: float) -> float:
        if not self.method_spec.use_adaptive_mutation:
            return self.config.search.base_mutation_rate
        adaptive = self.config.adaptive_mutation
        linear_decay = adaptive.p_max - (adaptive.p_max - adaptive.p_min) * progress
        diversity_feedback = adaptive.diversity_weight * (adaptive.target_diversity - diversity)
        mutation_rate = linear_decay + diversity_feedback
        return max(adaptive.p_min, min(adaptive.p_max, mutation_rate))

    def _log_row(
        self,
        iteration: int,
        phase: str,
        parent_id: str,
        candidate: CandidateRecord,
        best_candidate: CandidateRecord,
        mutation_rate: float,
        diversity: float,
        replaced: bool,
        elapsed_time: float,
    ) -> None:
        self.search_logger.log(
            {
                "run_id": self.run_id,
                "method": self.method,
                "seed": self.seed,
                "iteration": iteration,
                "phase": phase,
                "parent_id": parent_id,
                "child_id": candidate.arch_id,
                "fitness": candidate.fitness,
                "val_acc": candidate.val_acc,
                "params": candidate.params,
                "flops": candidate.flops,
                "acc_norm": candidate.acc_norm,
                "param_norm": candidate.param_norm,
                "flops_norm": candidate.flops_norm,
                "mutation_rate": mutation_rate,
                "population_diversity": diversity,
                "reward": candidate.reward,
                "replaced_or_not": replaced,
                "elapsed_time": elapsed_time,
                "train_loss": candidate.train_loss,
                "train_acc": candidate.train_acc,
                "controller_loss": candidate.controller_loss,
                "status": candidate.status,
                "error_message": candidate.error_message,
                "best_so_far_fitness": best_candidate.fitness,
                "best_so_far_val_acc": best_candidate.val_acc,
                "mutations": candidate.mutations,
            }
        )

    def _save_search_checkpoint(self, candidate: CandidateRecord) -> None:
        if candidate.state_dict is None:
            return
        payload = {
            "state_dict": candidate.state_dict,
            "architecture": candidate.architecture.to_dict(),
            "fitness": candidate.fitness,
            "val_acc": candidate.val_acc,
            "params": candidate.params,
            "flops": candidate.flops,
            "method": self.method,
            "seed": self.seed,
        }
        torch.save(payload, self.best_checkpoint_path)

    def _materialize_best_checkpoint(
        self,
        best_candidate: CandidateRecord,
        population: list[CandidateRecord],
    ) -> None:
        if self.best_checkpoint_path.exists():
            checkpoint = torch.load(self.best_checkpoint_path, map_location="cpu")
            checkpoint_arch_id = checkpoint.get("architecture", {}).get("arch_id")
            if checkpoint_arch_id == best_candidate.arch_id:
                return

        for candidate in population:
            if candidate.arch_id == best_candidate.arch_id and candidate.state_dict is not None:
                self._save_search_checkpoint(candidate)
                return

        self.logger.info(
            "Re-evaluating best searched architecture %s to save a search checkpoint.",
            best_candidate.arch_id,
        )
        output = self.evaluator.evaluate(best_candidate.architecture, parent_state_dict=None)
        self._save_search_checkpoint(
            CandidateRecord(
                architecture=best_candidate.architecture,
                val_acc=output.val_acc,
                val_loss=output.val_loss,
                params=output.params,
                flops=output.flops,
                fitness=best_candidate.fitness,
                train_acc=output.train_acc,
                train_loss=output.train_loss,
                state_dict=output.state_dict,
                phase="checkpoint_refresh",
            )
        )

    def _evaluate_candidate(
        self,
        architecture: CellArchitecture,
        parent: CandidateRecord | None,
        iteration: int,
        phase: str,
        mutations: list[MutationRecord],
    ) -> CandidateRecord:
        parent_state_dict = parent.state_dict if parent is not None else None
        output = self.evaluator.evaluate(
            architecture=architecture,
            parent_state_dict=parent_state_dict,
        )
        return CandidateRecord(
            architecture=architecture,
            val_acc=output.val_acc,
            val_loss=output.val_loss,
            params=output.params,
            flops=output.flops,
            fitness=output.val_acc,
            train_acc=output.train_acc,
            train_loss=output.train_loss,
            state_dict=output.state_dict,
            parent_id=parent.arch_id if parent is not None else "",
            iteration=iteration,
            mutations=[record.to_dict() for record in mutations],
            phase=phase,
        )

    def search(self) -> SearchResult:
        history: list[CandidateRecord] = []
        population: list[CandidateRecord] = []
        search_start = time.perf_counter()
        current_best_id = ""

        while len(population) < self.config.search.population_size:
            architecture = CellArchitecture.random(
                num_blocks=self.config.search.num_blocks_per_cell,
                rng=self.rng,
            )
            if any(candidate.arch_id == architecture.arch_id for candidate in history):
                continue

            try:
                candidate = self._evaluate_candidate(
                    architecture=architecture,
                    parent=None,
                    iteration=len(population),
                    phase="initialization",
                    mutations=[],
                )
            except Exception as exc:
                self.logger.exception("Initial candidate evaluation failed: %s", exc)
                if self.config.runtime.fail_fast:
                    raise
                continue

            history.append(candidate.clone_without_state())
            self._refresh_fitness(history, population, pending=candidate)
            population.append(candidate)

            best_history = self._best_from_history(history)
            if best_history.arch_id == candidate.arch_id and candidate.arch_id != current_best_id:
                self._save_search_checkpoint(candidate)
                current_best_id = candidate.arch_id

            diversity = population_diversity([item.architecture for item in population])
            self._log_row(
                iteration=len(population) - 1,
                phase="initialization",
                parent_id="",
                candidate=candidate,
                best_candidate=best_history,
                mutation_rate=self.config.search.base_mutation_rate,
                diversity=diversity,
                replaced=True,
                elapsed_time=time.perf_counter() - search_start,
            )

        for iteration in range(1, self.config.search.search_iterations + 1):
            diversity_before = population_diversity([item.architecture for item in population])
            progress = iteration / max(1, self.config.search.search_iterations)
            mutation_rate = self._mutation_rate(progress, diversity_before)
            num_mutations = num_mutations_from_rate(
                rate=mutation_rate,
                num_blocks=self.config.search.num_blocks_per_cell,
            )

            tournament_size = min(self.config.search.tournament_sample_size, len(population))
            tournament = self.rng.sample(population, tournament_size)
            parent = max(tournament, key=lambda candidate: candidate.fitness)
            worst = min(tournament, key=lambda candidate: candidate.fitness)

            log_probs: list[torch.Tensor] = []
            entropies: list[torch.Tensor] = []
            if self.controller is not None:
                proposal = self.controller.propose_mutations(
                    architecture=parent.architecture,
                    num_mutations=num_mutations,
                    progress=progress,
                    diversity=diversity_before,
                )
                child_architecture = proposal.architecture
                mutation_records = proposal.mutations
                log_probs = proposal.log_probs
                entropies = proposal.entropies
            else:
                child_architecture, mutation_records = apply_random_mutations(
                    architecture=parent.architecture,
                    rng=self.rng,
                    num_mutations=num_mutations,
                )

            try:
                child = self._evaluate_candidate(
                    architecture=child_architecture,
                    parent=parent,
                    iteration=iteration,
                    phase="search",
                    mutations=mutation_records,
                )
            except Exception as exc:
                self.logger.exception(
                    "Child evaluation failed at iteration %s for method %s: %s",
                    iteration,
                    self.method,
                    exc,
                )
                reward = -1.0
                controller_loss = (
                    self.controller.update(log_probs, entropies, reward) if self.controller is not None else 0.0
                )
                failure_candidate = CandidateRecord(
                    architecture=child_architecture,
                    val_acc=0.0,
                    val_loss=0.0,
                    params=0.0,
                    flops=0.0,
                    fitness=-1e9,
                    parent_id=parent.arch_id,
                    iteration=iteration,
                    mutations=[record.to_dict() for record in mutation_records],
                    reward=reward,
                    controller_loss=controller_loss,
                    phase="search",
                    status="failed",
                    error_message=str(exc),
                )
                best_history = self._best_from_history(history)
                self._log_row(
                    iteration=iteration,
                    phase="search",
                    parent_id=parent.arch_id,
                    candidate=failure_candidate,
                best_candidate=best_history,
                mutation_rate=mutation_rate,
                diversity=diversity_before,
                replaced=False,
                elapsed_time=time.perf_counter() - search_start,
                )
                if self.config.runtime.fail_fast:
                    raise
                continue

            history.append(child.clone_without_state())
            self._refresh_fitness(history, population, pending=child)

            reward = child.fitness - parent.fitness
            controller_loss = (
                self.controller.update(log_probs, entropies, reward) if self.controller is not None else 0.0
            )
            child.reward = reward
            child.controller_loss = controller_loss

            replaced = child.fitness > worst.fitness
            if replaced:
                worst_index = next(index for index, candidate in enumerate(population) if candidate is worst)
                population.pop(worst_index)
                population.append(child)

            best_history = self._best_from_history(history)
            if best_history.arch_id == child.arch_id and child.arch_id != current_best_id:
                self._save_search_checkpoint(child)
                current_best_id = child.arch_id

            diversity_after = population_diversity([item.architecture for item in population])
            self._log_row(
                iteration=iteration,
                phase="search",
                parent_id=parent.arch_id,
                candidate=child,
                best_candidate=best_history,
                mutation_rate=mutation_rate,
                diversity=diversity_after,
                replaced=replaced,
                elapsed_time=time.perf_counter() - search_start,
            )

        best_candidate = self._best_from_history(history)
        self._materialize_best_checkpoint(best_candidate, population)
        top_candidates = self._top_k_from_history(history)

        best_architecture_path = self.architecture_dir / "best_architecture.json"
        best_candidates_path = self.architecture_dir / "best_candidates.json"
        archive_path = self.architecture_dir / "search_archive.json"
        save_json(best_candidate.to_export_dict(), best_architecture_path)
        save_json([candidate.to_export_dict() for candidate in top_candidates], best_candidates_path)
        save_json([candidate.to_export_dict() for candidate in history], archive_path)

        return SearchResult(
            best_candidate=best_candidate,
            top_candidates=top_candidates,
            search_time=time.perf_counter() - search_start,
            best_checkpoint_path=str(self.best_checkpoint_path),
            best_architecture_path=str(best_architecture_path),
            candidates_path=str(best_candidates_path),
            archive_path=str(archive_path),
        )
