"""Build an NHI graph from leakage-safe telemetry features."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd
import torch

FEATURE_COLUMNS = [
    "feature_request_count",
    "feature_failed_requests",
    "feature_data_volume",
    "feature_hour",
    "feature_privilege_level",
    "feature_geographic_variance",
    "feature_failed_request_ratio",
    "feature_data_per_request",
]


@dataclass
class GraphSnapshot:
    """Homogeneous NHI graph tensors and their stable identity mapping."""

    node_ids: list[str]
    x: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor

    @property
    def index_by_nhi(self) -> dict[str, int]:
        """Map an NHI identifier to its row in ``x``."""
        return {nhi_id: index for index, nhi_id in enumerate(self.node_ids)}


def build_snapshot(
    frame: pd.DataFrame,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> GraphSnapshot:
    """Aggregate event features by NHI and connect NHIs sharing a resource.

    ``frame`` must be one chronological split (normally the training split).
    Features are averaged per NHI. The anomaly fraction is used only as a
    node-level training target; labels are never included in ``x``. Every pair of NHIs
    observed using the same ``resource_id`` receives an undirected edge.
    """
    required = {"nhi_id", "resource_id", "label", *feature_columns}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Graph input is missing columns: {sorted(missing)}")
    ordered = frame.sort_values(["nhi_id", "timestamp"] if "timestamp" in frame else ["nhi_id"])
    grouped = ordered.groupby("nhi_id", sort=True)
    node_ids = [str(value) for value in grouped.size().index]
    index = {nhi_id: position for position, nhi_id in enumerate(node_ids)}
    feature_rows = grouped[list(feature_columns)].mean().to_numpy(dtype=np.float32)
    # Rates remain informative when a long training history contains at least
    # one anomaly for most or all identities.
    labels = grouped["label"].mean().to_numpy(dtype=np.float32)
    if not np.isfinite(feature_rows).all():
        raise ValueError("Graph node features must all be finite")

    resource_users = (
        ordered.dropna(subset=["resource_id"])
        .groupby("resource_id")["nhi_id"]
        .apply(lambda values: sorted({str(value) for value in values}))
    )
    directed_edges: set[tuple[int, int]] = set()
    for users in resource_users:
        for first, second in combinations(users, 2):
            a, b = index[first], index[second]
            directed_edges.add((a, b))
            directed_edges.add((b, a))
    edges = sorted(directed_edges)
    edge_index = (
        torch.tensor(edges, dtype=torch.long).T.contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    return GraphSnapshot(
        node_ids=node_ids,
        x=torch.from_numpy(feature_rows),
        edge_index=edge_index,
        labels=torch.from_numpy(labels),
    )
