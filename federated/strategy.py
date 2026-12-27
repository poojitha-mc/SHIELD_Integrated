"""Round strategy for the local SHIELD FedAvg simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from federated import aggregation
from federated.client import ClientUpdate, FederatedClient


@dataclass(frozen=True)
class StrategyRound:
    """Updated global parameters and non-sensitive information from one round."""

    parameters: dict[str, torch.Tensor]
    client_losses: dict[str, float]
    client_samples: dict[str, int]
    aggregate_loss: float


class FedAvgStrategy:
    """Select clients, collect private updates, and delegate aggregation to FedAvg."""

    def __init__(self, participating_clients: tuple[str, ...] | None = None) -> None:
        self.participating_clients = participating_clients

    def select_clients(self, clients: list[FederatedClient]) -> list[FederatedClient]:
        """Return the configured cloud clients without exposing their local data."""
        if not clients:
            raise ValueError("A federated round needs at least one client.")
        if self.participating_clients is None:
            return list(clients)
        selected = [client for client in clients if client.cloud in self.participating_clients]
        if not selected:
            raise ValueError("No configured participating clients were found.")
        return selected

    def run_round(self, global_parameters: Mapping[str, torch.Tensor], clients: list[FederatedClient],
                  local_epochs: int) -> StrategyRound:
        """Run local training and weighted FedAvg, returning no raw telemetry."""
        selected = self.select_clients(clients)
        updates: list[ClientUpdate] = []
        for client in selected:
            client.set_parameters(dict(global_parameters))
            updates.append(client.train(local_epochs))
        averaged = aggregation.fed_avg([(update.parameters, update.sample_count) for update in updates])
        total_samples = sum(update.sample_count for update in updates)
        return StrategyRound(
            parameters=averaged,
            client_losses={update.cloud: update.training_loss for update in updates},
            client_samples={update.cloud: update.sample_count for update in updates},
            aggregate_loss=sum(update.training_loss * update.sample_count for update in updates) / total_samples,
        )