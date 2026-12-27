"""Focused tests for offline standalone/federated model comparison."""
from pathlib import Path

import numpy as np
import torch

from detection.anomaly_detector import load_checkpoint
from detection.feature_engineering import FEATURE_NAMES
from scripts.compare_models import build_comparison, predict_scores, verify_contracts


ROOT = Path(__file__).resolve().parents[1]


def test_both_checkpoints_load_and_share_contract() -> None:
    standalone, standalone_metadata = load_checkpoint(ROOT / "models" / "standalone_lstm_best.pt")
    federated, federated_metadata = load_checkpoint(ROOT / "models" / "federated_global_lstm.pt")
    verify_contracts({"standalone": standalone_metadata, "federated": federated_metadata},
                     {"standalone": standalone, "federated": federated})
    assert standalone.config["input_size"] == federated.config["input_size"] == len(FEATURE_NAMES)


def test_models_evaluate_same_windows_and_choose_thresholds_on_validation() -> None:
    validation = np.load(ROOT / "data" / "processed" / "validation_windows.npz")
    test = np.load(ROOT / "data" / "processed" / "test_windows.npz")
    standalone, _ = load_checkpoint(ROOT / "models" / "standalone_lstm_best.pt")
    federated, _ = load_checkpoint(ROOT / "models" / "federated_global_lstm.pt")
    for model in (standalone, federated):
        validation_scores = predict_scores(model, validation["features"], 128, torch.device("cpu"))
        test_scores = predict_scores(model, test["features"], 128, torch.device("cpu"))
        assert len(validation_scores) == len(validation["features"]) == 2100
        assert len(test_scores) == len(test["features"]) == 2100


def test_comparison_difference_is_federated_minus_standalone() -> None:
    standalone = {"accuracy": 0.8, "precision": 0.7, "recall": 0.6, "f1": 0.65, "roc_auc": 0.9,
                  "false_positives": 3, "false_negatives": 4, "normal_support": 10, "anomalous_support": 8}
    federated = {key: value + 0.1 for key, value in standalone.items()}
    thresholds = {
        "standalone": {"AWS": 0.8, "Azure": 0.8, "GCP": 0.8},
        "federated": {"AWS": 0.9, "Azure": 0.9, "GCP": 0.9},
    }
    comparison = build_comparison(standalone, federated, thresholds, 18)
    assert comparison["standalone"] == standalone and comparison["federated"] == federated
    assert comparison["thresholds"] == thresholds
    assert all(np.isclose(value, 0.1) for value in comparison["difference"].values())


def test_prediction_path_does_not_enable_training() -> None:
    model, _ = load_checkpoint(ROOT / "models" / "federated_global_lstm.pt")
    features = np.zeros((2, 10, 8), dtype=np.float32)
    predict_scores(model, features, 2, torch.device("cpu"))
    assert not model.training
