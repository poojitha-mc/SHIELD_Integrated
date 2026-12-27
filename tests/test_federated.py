"""Tests for the simulated federated-learning stage."""
from pathlib import Path

import numpy as np
import torch

from detection.anomaly_detector import LSTMAnomalyDetector, load_checkpoint
from federated.aggregation import fed_avg
from federated.client import FederatedClient
from federated.server import FederatedServer


def small_client(cloud: str, sample_count: int, seed: int) -> FederatedClient:
    generator = np.random.default_rng(seed)
    features = generator.normal(size=(sample_count, 4, 2)).astype(np.float32)
    labels = np.asarray([0, 1] * ((sample_count + 1) // 2), dtype=np.float32)[:sample_count]
    return FederatedClient(cloud, features, labels, LSTMAnomalyDetector(2, hidden_size=4), 4, 0.05, seed=seed)


def test_fed_avg_is_sample_weighted() -> None:
    result = fed_avg([({"weight": torch.tensor([1.0])}, 1), ({"weight": torch.tensor([5.0])}, 3)])
    assert torch.allclose(result["weight"], torch.tensor([4.0]))


def test_client_update_changes_parameters_and_contains_no_raw_telemetry() -> None:
    client = small_client("AWS", 8, 3)
    before = client.get_parameters()
    update = client.train(local_epochs=1)
    assert any(not torch.equal(before[name], update.parameters[name]) for name in before)
    assert not hasattr(update, "features") and not hasattr(update, "labels")
    assert update.sample_count == 8


def test_server_runs_configured_rounds_and_saves_loadable_global_checkpoint(tmp_path: Path) -> None:
    clients = [small_client("AWS", 4, 1), small_client("Azure", 8, 2), small_client("GCP", 12, 3)]
    server = FederatedServer(LSTMAnomalyDetector(2, hidden_size=4), clients, local_epochs=1)
    before = {name: value.clone() for name, value in server.global_model.state_dict().items()}
    history = server.train(rounds=2)
    assert len(history) == 2
    assert set(history[0].client_losses) == {"AWS", "Azure", "GCP"}
    assert history[0].client_samples == {"AWS": 4, "Azure": 8, "GCP": 12}
    assert any(not torch.equal(before[name], value) for name, value in server.global_model.state_dict().items())
    checkpoint = tmp_path / "federated_global_lstm.pt"
    server.save_global_checkpoint(checkpoint, {"federated_rounds": 2})
    loaded, metadata = load_checkpoint(checkpoint)
    assert isinstance(loaded, LSTMAnomalyDetector) and metadata["federated_rounds"] == 2