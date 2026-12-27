"""PyTorch LSTM behavioural anomaly detector for Person 1's standalone stage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset


class SequenceDataset(Dataset[tuple[Tensor, Tensor]]):
    """Wrap window tensors and their binary labels for a PyTorch DataLoader."""

    def __init__(self, features: Tensor | Any, labels: Tensor | Any) -> None:
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        if self.features.ndim != 3:
            raise ValueError("features must have shape (batch_size, sequence_length, feature_dim).")
        if len(self.features) != len(self.labels):
            raise ValueError("features and labels must have the same number of sequences.")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.features[index], self.labels[index]


class LSTMAnomalyDetector(nn.Module):
    """A compact LSTM that emits one anomaly logit per behavioural window.

    ``forward`` intentionally returns a logit for use with
    ``BCEWithLogitsLoss``. ``predict_scores`` applies sigmoid and is the public
    probability/anomaly-score interface.
    """

    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        if input_size < 1 or hidden_size < 1 or num_layers < 1:
            raise ValueError("input_size, hidden_size, and num_layers must be positive.")
        self.config = {"input_size": input_size, "hidden_size": hidden_size, "num_layers": num_layers, "dropout": dropout}
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, sequences: Tensor) -> Tensor:
        """Return one unbounded logit per sequence, shaped ``(batch_size,)``."""
        if sequences.ndim != 3 or sequences.shape[-1] != self.config["input_size"]:
            raise ValueError(f"Expected (batch, sequence, {self.config['input_size']}) input; received {tuple(sequences.shape)}.")
        _, (hidden, _) = self.lstm(sequences)
        return self.classifier(hidden[-1]).squeeze(-1)

    @torch.no_grad()
    def predict_scores(self, sequences: Tensor) -> Tensor:
        """Return sigmoid anomaly scores in the inclusive range [0, 1]."""
        return torch.sigmoid(self.forward(sequences))


def save_checkpoint(path: Path, model: LSTMAnomalyDetector, metadata: dict[str, Any]) -> None:
    """Save model weights plus enough metadata to recreate its input contract."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "model_config": model.config, **metadata}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[LSTMAnomalyDetector, dict[str, Any]]:
    """Load a saved detector and its experiment metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = LSTMAnomalyDetector(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
