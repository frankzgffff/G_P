"""Partial parameter inheritance for parent-to-child search candidates."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def inherit_compatible_parameters(
    model: nn.Module,
    parent_state_dict: dict[str, Any] | None,
) -> dict[str, int]:
    if not parent_state_dict:
        return {"matched": 0, "total": len(model.state_dict())}

    child_state = model.state_dict()
    matched = 0
    for key, value in parent_state_dict.items():
        if key not in child_state:
            continue
        child_tensor = child_state[key]
        if not isinstance(value, torch.Tensor):
            continue
        if child_tensor.shape != value.shape:
            continue
        child_state[key] = value.detach().cpu().clone()
        matched += 1
    model.load_state_dict(child_state, strict=False)
    return {"matched": matched, "total": len(child_state)}
