"""Load a trained GraphSAGE model and score one NHI identity."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch

from .builder import GraphSnapshot
from .sage_model import GraphSAGE


class GraphSAGEScorer:
    """Return a [0, 1] structural score for an NHI in a graph snapshot."""

    def __init__(self, checkpoint_path: Path, device: str = "cpu") -> None:
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = GraphSAGE(
            input_size=int(checkpoint["input_size"]),
            hidden_size=int(checkpoint["hidden_size"]),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.node_ids = list(checkpoint["node_ids"])
        self.node_features = torch.as_tensor(checkpoint["node_features"], dtype=torch.float32)
        self.edge_index = torch.as_tensor(checkpoint["edge_index"], dtype=torch.long)
        self.index_by_nhi = {nhi_id: index for index, nhi_id in enumerate(self.node_ids)}

    @torch.no_grad()
    def score(
        self,
        nhi_id: str,
        behavior_vector: Optional[Sequence[float]] = None,
        graph: Optional[GraphSnapshot] = None,
    ) -> float:
        """Score a known NHI; optionally replace its features with live behavior."""
        if graph is None:
            node_ids, x, edges = self.node_ids, self.node_features.clone(), self.edge_index
            index_by_nhi = self.index_by_nhi
        else:
            node_ids, x, edges = graph.node_ids, graph.x.clone(), graph.edge_index
            index_by_nhi = graph.index_by_nhi
        if nhi_id not in index_by_nhi:
            raise KeyError(f"NHI {nhi_id!r} is not present in the GraphSAGE graph")
        node_index = index_by_nhi[nhi_id]
        if behavior_vector is not None:
            if len(behavior_vector) != x.shape[1]:
                raise ValueError(f"Expected {x.shape[1]} behavior features")
            x[node_index] = torch.as_tensor(behavior_vector, dtype=x.dtype)
        logits = self.model(x.to(self.device), edges.to(self.device))
        return float(torch.sigmoid(logits[node_index]).item())
