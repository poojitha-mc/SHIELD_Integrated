"""Small mean-aggregating GraphSAGE network implemented with PyTorch."""

from __future__ import annotations

import torch
from torch import nn


class MeanSAGEConv(nn.Module):
    """GraphSAGE mean neighbor aggregation followed by a linear transform."""

    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_size * 2, output_size)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        neighbor_sum = torch.zeros_like(x)
        degree = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        if edge_index.numel():
            source, target = edge_index[0], edge_index[1]
            neighbor_sum.index_add_(0, target, x[source])
            degree.index_add_(0, target, torch.ones((target.numel(), 1), device=x.device, dtype=x.dtype))
        neighbor_mean = neighbor_sum / degree.clamp_min(1.0)
        return self.linear(torch.cat((x, neighbor_mean), dim=1))


class GraphSAGE(nn.Module):
    """Node-level anomaly classifier whose sigmoid output is structural risk."""

    def __init__(self, input_size: int = 8, hidden_size: int = 32) -> None:
        super().__init__()
        self.conv1 = MeanSAGEConv(input_size, hidden_size)
        self.conv2 = MeanSAGEConv(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return one anomaly logit per NHI node."""
        hidden = torch.relu(self.conv1(x, edge_index))
        hidden = torch.relu(self.conv2(hidden, edge_index))
        return self.output(hidden).squeeze(-1)
