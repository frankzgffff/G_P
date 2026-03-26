"""Mutation and diversity helpers for architectures."""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.search_space.architecture import CellArchitecture, OPERATIONS, TOKEN_NAMES


@dataclass
class MutationRecord:
    block_index: int
    token_name: str
    old_value: int | str
    new_value: int | str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "block_index": self.block_index,
            "token_name": self.token_name,
            "old_value": self.old_value,
            "new_value": self.new_value,
        }


def token_position_to_spec(token_position: int) -> tuple[int, str]:
    block_index = token_position // 4
    token_name = TOKEN_NAMES[token_position % 4]
    return block_index, token_name


def num_mutations_from_rate(rate: float, num_blocks: int) -> int:
    mutations = int(round(rate * num_blocks))
    return max(1, min(num_blocks, mutations))


def _different_input(block_index: int, current_value: int, rng: random.Random) -> int:
    candidates = [item for item in range(block_index + 2) if item != current_value]
    return rng.choice(candidates)


def _different_operation(current_value: str, rng: random.Random) -> str:
    candidates = [item for item in OPERATIONS if item != current_value]
    return rng.choice(candidates)


def apply_random_mutations(
    architecture: CellArchitecture,
    rng: random.Random,
    num_mutations: int,
) -> tuple[CellArchitecture, list[MutationRecord]]:
    current = architecture
    records: list[MutationRecord] = []
    available_positions = list(range(current.token_count))
    rng.shuffle(available_positions)

    for token_position in available_positions[:num_mutations]:
        block_index, token_name = token_position_to_spec(token_position)
        old_value = current.token_value(block_index, token_name)
        if token_name.startswith("input"):
            new_value = _different_input(block_index, int(old_value), rng)
        else:
            new_value = _different_operation(str(old_value), rng)
        current = current.mutate_token(block_index, token_name, new_value)
        records.append(
            MutationRecord(
                block_index=block_index,
                token_name=token_name,
                old_value=old_value,
                new_value=new_value,
            )
        )

    if not records:
        return apply_random_mutations(architecture, rng, num_mutations=1)
    return current, records


def normalized_hamming_distance(first: CellArchitecture, second: CellArchitecture) -> float:
    first_encoding = first.encoding()
    second_encoding = second.encoding()
    mismatches = sum(int(left != right) for left, right in zip(first_encoding, second_encoding, strict=True))
    return mismatches / max(1, len(first_encoding))


def population_diversity(architectures: list[CellArchitecture]) -> float:
    if len(architectures) < 2:
        return 0.0
    pairwise = []
    for index, left in enumerate(architectures):
        for right in architectures[index + 1 :]:
            pairwise.append(normalized_hamming_distance(left, right))
    if not pairwise:
        return 0.0
    return sum(pairwise) / len(pairwise)
