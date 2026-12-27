"""Simulated cloud client for local LSTM training."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from detection.anomaly_detector import LSTMAnomalyDetector, SequenceDataset


@dataclass(frozen=True)
class ClientUpdate:
    """Information a client sends to the federated server after local training."""

    cloud: str
    parameters: dict[str, torch.Tensor]
    sample_count: int
    training_loss: float


class FederatedClient:
    """Own one cloud's windows and a private copy of the shared detector."""

    def __init__(self, cloud: str, features: np.ndarray, labels: np.ndarray, model: LSTMAnomalyDetector,
                 batch_size: int, learning_rate: float, device: torch.device | str = "cpu", seed: int = 42) -> None:
        if len(features) == 0:
            raise ValueError(f"{cloud} client has no training windows.")
        if len(features) != len(labels):
            raise ValueError("Client features and labels must have the same length.")
        self.cloud = cloud
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.model = model.to(device)
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.seed = seed

    def set_parameters(self, parameters: dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict({name: value.detach().clone() for name, value in parameters.items()})

    def get_parameters(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()}

    def train(self, local_epochs: int) -> ClientUpdate:
        """Train only on this client's windows and return parameters, never records."""
        if local_epochs < 1:
            raise ValueError("local_epochs must be positive.")
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(SequenceDataset(self.features, self.labels), batch_size=self.batch_size,
                            shuffle=True, generator=generator)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = Adam(self.model.parameters(), lr=self.learning_rate)
        self.model.train()
        total_loss = 0.0
        for _ in range(local_epochs):
            epoch_loss = 0.0
            for sequences, targets in loader:
                sequences, targets = sequences.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(sequences), targets)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(targets)
            total_loss = epoch_loss / len(loader.dataset)
        return ClientUpdate(self.cloud, self.get_parameters(), len(self.features), total_loss)