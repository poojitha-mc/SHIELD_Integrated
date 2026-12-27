"""Focused tests for the SHIELD federated round strategy."""
from unittest.mock import patch

import torch

from detection.anomaly_detector import LSTMAnomalyDetector
from federated.client import FederatedClient
from federated.strategy import FedAvgStrategy

from tests.test_federated import small_client


def test_all_cloud_clients_participate_without_raw_telemetry() -> None:
    clients = [small_client("AWS", 4, 1), small_client("Azure", 8, 2), small_client("GCP", 12, 3)]
    strategy = FedAvgStrategy()
    initial = LSTMAnomalyDetector(2, hidden_size=4).state_dict()
    result = strategy.run_round(initial, clients, local_epochs=1)
    assert set(result.client_losses) == {"AWS", "Azure", "GCP"}
    assert result.client_samples == {"AWS": 4, "Azure": 8, "GCP": 12}
    assert not hasattr(result, "features") and not hasattr(result, "labels")


def test_strategy_delegates_aggregation_to_existing_fed_avg() -> None:
    clients = [small_client("AWS", 4, 1), small_client("Azure", 8, 2)]
    strategy = FedAvgStrategy()
    initial = LSTMAnomalyDetector(2, hidden_size=4).state_dict()
    with patch("federated.aggregation.fed_avg", wraps=__import__("federated.aggregation", fromlist=["fed_avg"]).fed_avg) as fed_avg:
        strategy.run_round(initial, clients, local_epochs=1)
    fed_avg.assert_called_once()


def test_strategy_produces_updated_global_parameters_and_supports_selection() -> None:
    clients = [small_client("AWS", 4, 1), small_client("Azure", 8, 2), small_client("GCP", 12, 3)]
    strategy = FedAvgStrategy(("AWS", "GCP"))
    initial = LSTMAnomalyDetector(2, hidden_size=4).state_dict()
    result = strategy.run_round(initial, clients, local_epochs=1)
    assert set(result.client_samples) == {"AWS", "GCP"}
    assert any(not torch.equal(initial[name], value) for name, value in result.parameters.items())