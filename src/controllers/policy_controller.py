"""Lightweight REINFORCE mutation controller."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.distributions import Categorical

from src.config import ControllerConfig
from src.search_space.architecture import CellArchitecture, OPERATIONS
from src.search_space.mutation import MutationRecord, token_position_to_spec


@dataclass
class ControllerProposal:
    architecture: CellArchitecture
    mutations: list[MutationRecord]
    log_probs: list[torch.Tensor]
    entropies: list[torch.Tensor]


class MutationController(nn.Module):
    def __init__(self, num_blocks: int, config: ControllerConfig) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.num_tokens = num_blocks * 4
        self.max_inputs = num_blocks + 1
        self.num_ops = len(OPERATIONS)
        self.config = config

        self.value_embedding = nn.Embedding(self.max_inputs + self.num_ops, config.embedding_dim)
        self.position_embedding = nn.Embedding(self.num_tokens, config.embedding_dim)
        self.backbone = nn.Sequential(
            nn.Linear(config.embedding_dim + 2, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
        )
        self.token_head = nn.Linear(config.hidden_dim, self.num_tokens)
        self.input_head = nn.Linear(config.hidden_dim, self.max_inputs)
        self.op_head = nn.Linear(config.hidden_dim, self.num_ops)

    def encode_architecture(self, architecture: CellArchitecture) -> torch.Tensor:
        encoded = []
        for token_position, value in enumerate(architecture.encoding()):
            if token_position % 2 == 0:
                encoded.append(value)
            else:
                encoded.append(self.max_inputs + value)
        return torch.tensor(encoded, dtype=torch.long)

    def forward(
        self,
        architecture: CellArchitecture,
        progress: float,
        diversity: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoding = self.encode_architecture(architecture).to(device)
        positions = torch.arange(self.num_tokens, device=device)
        embedded = self.value_embedding(encoding) + self.position_embedding(positions)
        pooled = embedded.mean(dim=0)
        features = torch.cat(
            [pooled, torch.tensor([progress, diversity], device=device, dtype=torch.float32)],
            dim=0,
        )
        hidden = self.backbone(features)
        return self.token_head(hidden), self.input_head(hidden), self.op_head(hidden)


class ControllerAgent:
    def __init__(self, num_blocks: int, config: ControllerConfig, device: torch.device) -> None:
        self.device = device
        self.config = config
        self.network = MutationController(num_blocks=num_blocks, config=config).to(device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.baseline = 0.0

    def _masked_distribution(self, logits: torch.Tensor, allowed_indices: list[int]) -> Categorical:
        masked = torch.full_like(logits, fill_value=-1e9)
        masked[allowed_indices] = logits[allowed_indices]
        return Categorical(logits=masked)

    def propose_mutations(
        self,
        architecture: CellArchitecture,
        num_mutations: int,
        progress: float,
        diversity: float,
    ) -> ControllerProposal:
        current = architecture
        mutations: list[MutationRecord] = []
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        used_positions: set[int] = set()

        for _ in range(num_mutations):
            token_logits, input_logits, op_logits = self.network(
                architecture=current,
                progress=progress,
                diversity=diversity,
                device=self.device,
            )

            remaining_positions = [item for item in range(current.token_count) if item not in used_positions]
            if not remaining_positions:
                remaining_positions = list(range(current.token_count))
                used_positions.clear()

            token_dist = self._masked_distribution(token_logits, remaining_positions)
            token_sample = token_dist.sample()
            token_position = int(token_sample.item())
            block_index, token_name = token_position_to_spec(token_position)
            old_value = current.token_value(block_index, token_name)

            if token_name.startswith("input"):
                allowed_inputs = [item for item in range(block_index + 2) if item != int(old_value)]
                value_dist = self._masked_distribution(input_logits, allowed_inputs)
                value_sample = value_dist.sample()
                new_value = int(value_sample.item())
            else:
                allowed_ops = [
                    index for index, op_name in enumerate(OPERATIONS) if op_name != str(old_value)
                ]
                value_dist = self._masked_distribution(op_logits, allowed_ops)
                value_sample = value_dist.sample()
                new_value = OPERATIONS[int(value_sample.item())]

            current = current.mutate_token(block_index, token_name, new_value)
            used_positions.add(token_position)
            mutations.append(
                MutationRecord(
                    block_index=block_index,
                    token_name=token_name,
                    old_value=old_value,
                    new_value=new_value,
                )
            )
            log_probs.append(token_dist.log_prob(token_sample) + value_dist.log_prob(value_sample))
            entropies.append(token_dist.entropy() + value_dist.entropy())

        return ControllerProposal(
            architecture=current,
            mutations=mutations,
            log_probs=log_probs,
            entropies=entropies,
        )

    def update(self, log_probs: list[torch.Tensor], entropies: list[torch.Tensor], reward: float) -> float:
        if not log_probs or not math.isfinite(reward):
            return 0.0
        baseline = self.baseline
        advantage = reward - baseline
        policy_loss = -torch.stack(log_probs).mean() * advantage
        entropy_bonus = torch.stack(entropies).mean() if entropies else torch.tensor(0.0, device=self.device)
        loss = policy_loss - self.config.entropy_weight * entropy_bonus

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        self.baseline = (
            self.config.baseline_momentum * self.baseline
            + (1.0 - self.config.baseline_momentum) * reward
        )
        return float(loss.item())
