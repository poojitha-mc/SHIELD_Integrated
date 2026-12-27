"""Unit tests for the standalone LSTM detector."""
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from detection.anomaly_detector import LSTMAnomalyDetector, SequenceDataset, load_checkpoint, save_checkpoint


def test_model_output_shape_and_score_range() -> None:
    model = LSTMAnomalyDetector(input_size=8, hidden_size=12)
    input_tensor = torch.randn(4, 10, 8)
    assert model(input_tensor).shape == (4,)
    scores = model.predict_scores(input_tensor)
    assert scores.shape == (4,) and torch.all((scores >= 0) & (scores <= 1))


def test_training_step_and_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(3); features = torch.randn(8, 10, 8); labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    model = LSTMAnomalyDetector(input_size=8, hidden_size=8); optimizer = Adam(model.parameters(), lr=0.01); criterion = nn.BCEWithLogitsLoss()
    sequences, targets = next(iter(DataLoader(SequenceDataset(features, labels), batch_size=4)))
    loss = criterion(model(sequences), targets); loss.backward(); optimizer.step()
    checkpoint = tmp_path / "model.pt"; save_checkpoint(checkpoint, model, {"feature_order": ["f"] * 8, "sequence_length": 10})
    loaded, metadata = load_checkpoint(checkpoint); assert metadata["sequence_length"] == 10
    assert torch.all((loaded.predict_scores(features) >= 0) & (loaded.predict_scores(features) <= 1))
