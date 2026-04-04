from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
from torch import nn


def model_size_mb(model: nn.Module) -> float:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    return total / (1024 ** 2)


def weighted_average(states_and_weights: Iterable[Tuple[Dict[str, torch.Tensor], float]]) -> Dict[str, torch.Tensor]:
    pairs = list(states_and_weights)
    total_weight = sum(w for _, w in pairs)
    if total_weight <= 0:
        raise ValueError("Total weight must be positive")

    keys = pairs[0][0].keys()
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        acc = None
        for st, w in pairs:
            part = st[k].float() * (w / total_weight)
            acc = part if acc is None else acc + part
        out[k] = acc
    return out


def average_states(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not states:
        raise ValueError("Need at least one state")
    keys = states[0].keys()
    out: Dict[str, torch.Tensor] = {}
    n = float(len(states))
    for k in keys:
        acc = sum(st[k].float() for st in states) / n
        out[k] = acc
    return out
