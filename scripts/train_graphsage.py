"""Train GraphSAGE on training-only NHI features and validate on future events."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from graph.builder import FEATURE_COLUMNS, build_snapshot
from graph.sage_model import GraphSAGE

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _validation_tensors(frame: pd.DataFrame, node_ids: list[str]):
    grouped = frame.groupby("nhi_id", sort=True)
    means = grouped[FEATURE_COLUMNS].mean()
    labels = grouped["label"].mean()
    aligned_x = means.reindex(node_ids).fillna(0.0).to_numpy(dtype="float32")
    aligned_y = labels.reindex(node_ids).fillna(0.0).to_numpy(dtype="float32")
    return torch.from_numpy(aligned_x), torch.from_numpy(aligned_y)


def train(train_path: Path, validation_path: Path, output_path: Path, epochs: int = 300) -> dict:
    """Fit a resource-sharing GraphSAGE classifier and save its checkpoint."""
    train_frame = pd.read_csv(train_path)
    validation_frame = pd.read_csv(validation_path)
    graph = build_snapshot(train_frame)
    validation_x, validation_y = _validation_tensors(validation_frame, graph.node_ids)
    model = GraphSAGE(input_size=len(FEATURE_COLUMNS), hidden_size=32)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    best_mae = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(graph.x, graph.edge_index)
        loss = loss_fn(torch.sigmoid(logits), graph.labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(validation_x, graph.edge_index)).numpy()
        mae = float(abs(validation_y.numpy() - probabilities).mean())
        if mae < best_mae:
            best_mae = mae
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("GraphSAGE training did not produce a model checkpoint")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "input_size": len(FEATURE_COLUMNS),
            "hidden_size": 32,
            "feature_columns": FEATURE_COLUMNS,
            "node_ids": graph.node_ids,
            "node_features": graph.x,
            "edge_index": graph.edge_index,
            "validation_mae": best_mae,
        },
        output_path,
    )
    return {"nodes": len(graph.node_ids), "directed_edges": graph.edge_index.shape[1], "validation_mae": best_mae}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROJECT_ROOT / "data/processed/train_features.csv")
    parser.add_argument("--validation", type=Path, default=PROJECT_ROOT / "data/processed/validation_features.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/graphsage.pt")
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    print(train(args.train, args.validation, args.output, args.epochs))


if __name__ == "__main__":
    main()
