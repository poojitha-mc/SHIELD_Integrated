"""Parameter aggregation utilities for the SHIELD federated simulation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor


def fed_avg(updates: Sequence[tuple[Mapping[str, Tensor], int]]) -> dict[str, Tensor]:
    """Return a sample-count weighted average of client state dictionaries."""
    if not updates:
        raise ValueError("FedAvg requires at least one client update.")
    if any(sample_count <= 0 for _, sample_count in updates):
        raise ValueError("Client sample counts must be positive.")
    keys = tuple(updates[0][0])
    if any(tuple(parameters) != keys for parameters, _ in updates):
        raise ValueError("All client state dictionaries must have the same keys.")
    total_samples = sum(sample_count for _, sample_count in updates)
    aggregated: dict[str, Tensor] = {}
    for key in keys:
        values = [parameters[key] for parameters, _ in updates]
        if any(value.shape != values[0].shape for value in values):
            raise ValueError(f"State tensor shapes differ for {key!r}.")
        if not torch.is_floating_point(values[0]):
            aggregated[key] = values[0].clone()
            continue
        result = torch.zeros_like(values[0])
        for value, (_, sample_count) in zip(values, updates):
            result.add_(value, alpha=sample_count / total_samples)
        aggregated[key] = result
    return aggregated