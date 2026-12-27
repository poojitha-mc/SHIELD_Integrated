"""Federated server and round orchestration for SHIELD."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from detection.anomaly_detector import LSTMAnomalyDetector, save_checkpoint
from federated.client import FederatedClient
from federated.strategy import FedAvgStrategy


@dataclass(frozen=True)
class RoundResult:
    """Serializable summary of one federated round."""

    round_number: int
    client_losses: dict[str, float]
    client_samples: dict[str, int]
    aggregate_loss: float


class FederatedServer:
    """Coordinate clients while retaining only the global model and summaries."""

    def __init__(self, model: LSTMAnomalyDetector, clients: list[FederatedClient], local_epochs: int,
                 device: torch.device | str = "cpu", strategy: FedAvgStrategy | None = None) -> None:
        if not clients:
            raise ValueError("A federated server needs at least one client.")
        self.global_model = model.to(device)
        self.clients = clients
        self.local_epochs = local_epochs
        self.device = torch.device(device)
        self.strategy = strategy or FedAvgStrategy()
        self.history: list[RoundResult] = []

    def run_round(self, round_number: int) -> RoundResult:
        global_parameters = {name: value.detach().cpu().clone() for name, value in self.global_model.state_dict().items()}
        strategy_result = self.strategy.run_round(global_parameters, self.clients, self.local_epochs)
        self.global_model.load_state_dict(strategy_result.parameters)
        result = RoundResult(
            round_number=round_number,
            client_losses=strategy_result.client_losses,
            client_samples=strategy_result.client_samples,
            aggregate_loss=strategy_result.aggregate_loss,
        )
        self.history.append(result)
        return result

    def train(self, rounds: int) -> list[RoundResult]:
        if rounds < 1:
            raise ValueError("rounds must be positive.")
        for round_number in range(1, rounds + 1):
            result = self.run_round(round_number)
            print(f"round={round_number} aggregate_loss={result.aggregate_loss:.6f} "
                  f"client_losses={result.client_losses}")
        return self.history

    def save_global_checkpoint(self, path: Path, metadata: dict[str, Any]) -> None:
        """Persist the global detector using the existing checkpoint format."""
        save_checkpoint(path, self.global_model, metadata)