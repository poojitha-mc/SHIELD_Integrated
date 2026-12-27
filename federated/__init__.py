"""Federated-learning components for the SHIELD simulation."""

from federated.aggregation import fed_avg
from federated.client import ClientUpdate, FederatedClient
from federated.server import FederatedServer, RoundResult
from federated.strategy import FedAvgStrategy, StrategyRound

__all__ = ["ClientUpdate", "FederatedClient", "FederatedServer", "FedAvgStrategy", "RoundResult", "StrategyRound", "fed_avg"]
"""Person 1 federated-learning package (later phases)."""
