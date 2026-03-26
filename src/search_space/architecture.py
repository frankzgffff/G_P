"""Cell architecture definition and serialization."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field


OPERATIONS = [
    "sep_conv_3x3",
    "sep_conv_5x5",
    "sep_conv_7x7",
    "avg_pool_3x3",
    "max_pool_3x3",
    "identity",
]
TOKEN_NAMES = ("input1", "op1", "input2", "op2")


@dataclass
class BlockSpec:
    input1: int
    op1: str
    input2: int
    op2: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "input1": self.input1,
            "op1": self.op1,
            "input2": self.input2,
            "op2": self.op2,
        }


@dataclass
class CellArchitecture:
    num_blocks: int
    blocks: list[BlockSpec]
    arch_id: str = field(default="")

    def __post_init__(self) -> None:
        self.validate()
        if not self.arch_id:
            self.arch_id = self.compute_arch_id()

    def validate(self) -> None:
        if len(self.blocks) != self.num_blocks:
            raise ValueError(
                f"Architecture block count mismatch: expected {self.num_blocks}, got {len(self.blocks)}."
            )
        for block_index, block in enumerate(self.blocks):
            valid_inputs = self.available_inputs(block_index)
            if block.input1 not in valid_inputs or block.input2 not in valid_inputs:
                raise ValueError(
                    f"Invalid input index in block {block_index}. Valid inputs: {valid_inputs}."
                )
            if block.op1 not in OPERATIONS or block.op2 not in OPERATIONS:
                raise ValueError(f"Invalid operation in block {block_index}.")

    def compute_arch_id(self) -> str:
        payload = json.dumps(self.to_dict(include_id=False), sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def available_inputs(self, block_index: int) -> list[int]:
        return list(range(block_index + 2))

    def to_dict(self, include_id: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "num_blocks": self.num_blocks,
            "blocks": [block.to_dict() for block in self.blocks],
            "encoding": self.encoding(),
        }
        if include_id:
            payload["arch_id"] = self.arch_id
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "CellArchitecture":
        blocks = [
            BlockSpec(
                input1=int(block["input1"]),
                op1=str(block["op1"]),
                input2=int(block["input2"]),
                op2=str(block["op2"]),
            )
            for block in payload["blocks"]
        ]
        return cls(
            num_blocks=int(payload["num_blocks"]),
            blocks=blocks,
            arch_id=str(payload.get("arch_id", "")),
        )

    @classmethod
    def random(cls, num_blocks: int, rng: random.Random) -> "CellArchitecture":
        blocks = []
        for block_index in range(num_blocks):
            valid_inputs = list(range(block_index + 2))
            blocks.append(
                BlockSpec(
                    input1=rng.choice(valid_inputs),
                    op1=rng.choice(OPERATIONS),
                    input2=rng.choice(valid_inputs),
                    op2=rng.choice(OPERATIONS),
                )
            )
        return cls(num_blocks=num_blocks, blocks=blocks)

    def encoding(self) -> list[int]:
        encoded: list[int] = []
        for block in self.blocks:
            encoded.extend(
                [
                    block.input1,
                    OPERATIONS.index(block.op1),
                    block.input2,
                    OPERATIONS.index(block.op2),
                ]
            )
        return encoded

    @property
    def token_count(self) -> int:
        return self.num_blocks * 4

    def token_value(self, block_index: int, token_name: str) -> int | str:
        block = self.blocks[block_index]
        return getattr(block, token_name)

    def mutate_token(self, block_index: int, token_name: str, new_value: int | str) -> "CellArchitecture":
        updated_blocks = [BlockSpec(**block.to_dict()) for block in self.blocks]
        setattr(updated_blocks[block_index], token_name, new_value)
        return CellArchitecture(num_blocks=self.num_blocks, blocks=updated_blocks)
