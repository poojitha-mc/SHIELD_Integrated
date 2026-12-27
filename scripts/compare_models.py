"""Compare the saved standalone and federated LSTM models on frozen test windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from detection.anomaly_detector import LSTMAnomalyDetector, SequenceDataset, load_checkpoint
from detection.feature_engineering import FEATURE_NAMES, PROJECT_ROOT
from scripts.evaluate_federated import (calculate_metrics, apply_cloud_thresholds,
                                        load_frozen_cloud_ids,
                                        load_frozen_test_set, select_cloud_thresholds)


NUMERIC_METRICS = (
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "false_positives", "false_negatives", "normal_support", "anomalous_support",
)


def verify_contracts(checkpoints: dict[str, dict[str, Any]], models: dict[str, LSTMAnomalyDetector]) -> None:
    """Fail clearly if either checkpoint differs from the shared test contract."""
    reference = checkpoints["standalone"]
    for name in ("standalone", "federated"):
        checkpoint = checkpoints[name]
        model = models[name]
        if checkpoint.get("feature_order") != list(FEATURE_NAMES):
            raise ValueError(f"{name} checkpoint feature order is incompatible with the frozen test contract.")
        if int(checkpoint.get("sequence_length", -1)) != 10:
            raise ValueError(f"{name} checkpoint sequence length is incompatible with the frozen test contract.")
        if int(model.config["input_size"]) != len(FEATURE_NAMES):
            raise ValueError(f"{name} checkpoint input dimension is incompatible with the frozen test contract.")
        if int(checkpoint["sequence_length"]) != int(reference["sequence_length"]):
            raise ValueError("The two checkpoints use different sequence lengths.")
        if model.config != models["standalone"].config:
            raise ValueError("The two checkpoints use incompatible LSTM model configurations.")


def predict_scores(model: LSTMAnomalyDetector, features: np.ndarray, batch_size: int,
                   device: torch.device) -> np.ndarray:
    """Run inference only; this function has no optimizer or training step."""
    loader = DataLoader(SequenceDataset(features, np.zeros(len(features), dtype=np.float32)),
                        batch_size=batch_size, shuffle=False)
    scores: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for sequences, _ in loader:
            scores.append(model.predict_scores(sequences.to(device)).cpu().numpy())
    return np.concatenate(scores)


def build_comparison(standalone: dict[str, Any], federated: dict[str, Any],
                     thresholds: dict[str, dict[str, float]], test_windows: int) -> dict[str, Any]:
    difference = {metric: federated[metric] - standalone[metric] for metric in NUMERIC_METRICS}
    return {"thresholds": thresholds, "test_windows": test_windows,
            "standalone": standalone, "federated": federated, "difference": difference}


def save_comparison_plot(results_dir: Path, comparison: dict[str, Any]) -> None:
    metric_names = ("accuracy", "precision", "recall", "f1", "roc_auc")
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    positions = np.arange(len(metric_names))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(positions - width / 2, [comparison["standalone"][metric] for metric in metric_names], width, label="Standalone")
    axis.bar(positions + width / 2, [comparison["federated"][metric] for metric in metric_names], width, label="Federated")
    axis.set_ylim(0, 1.05)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Score")
    axis.set_title("Standalone vs federated global LSTM")
    axis.legend()
    figure.tight_layout()
    figure.savefig(results_dir / "model_comparison.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--standalone-checkpoint", type=Path, default=PROJECT_ROOT / "models" / "standalone_lstm_best.pt")
    parser.add_argument("--federated-checkpoint", type=Path, default=PROJECT_ROOT / "models" / "federated_global_lstm.pt")
    parser.add_argument("--validation-data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "validation_windows.npz")
    parser.add_argument("--test-data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "test_windows.npz")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    standalone_model, standalone_checkpoint = load_checkpoint(args.standalone_checkpoint, device)
    federated_model, federated_checkpoint = load_checkpoint(args.federated_checkpoint, device)
    models = {"standalone": standalone_model, "federated": federated_model}
    checkpoints = {"standalone": standalone_checkpoint, "federated": federated_checkpoint}
    verify_contracts(checkpoints, models)
    validation_features, validation_labels = load_frozen_test_set(args.validation_data)
    validation_cloud_ids = load_frozen_cloud_ids(args.validation_data)
    features, labels = load_frozen_test_set(args.test_data)
    cloud_ids = load_frozen_cloud_ids(args.test_data)
    if features.ndim != 3 or features.shape[1] != 10 or features.shape[2] != len(FEATURE_NAMES):
        raise ValueError(f"Frozen test data has incompatible shape: {features.shape}.")
    if validation_features.ndim != 3 or validation_features.shape[1:] != features.shape[1:]:
        raise ValueError(f"Frozen validation data has incompatible shape: {validation_features.shape}.")
    batch_size = int(config["lstm_training"]["batch_size"])
    validation_scores = {name: predict_scores(model, validation_features, batch_size, device)
                         for name, model in models.items()}
    validation_selection = {
        name: select_cloud_thresholds(validation_scores[name], validation_labels, validation_cloud_ids)
        for name in models
    }
    thresholds = {name: selection[0] for name, selection in validation_selection.items()}
    validation_f1 = {name: selection[1] for name, selection in validation_selection.items()}
    scores = {name: predict_scores(model, features, int(config["lstm_training"]["batch_size"]), device)
              for name, model in models.items()}
    test_thresholds = {name: apply_cloud_thresholds(cloud_ids, thresholds[name]) for name in models}
    metrics = {name: calculate_metrics(scores[name], labels, test_thresholds[name]) for name in models}
    comparison = build_comparison(metrics["standalone"], metrics["federated"], thresholds, len(labels))
    comparison["per_cloud_test_metrics"] = {
        name: {
            cloud: calculate_metrics(scores[name][cloud_ids == cloud], labels[cloud_ids == cloud], threshold)
            for cloud, threshold in thresholds[name].items()
        }
        for name in models
    }
    comparison["validation_f1_at_threshold"] = validation_f1
    comparison["validation_dataset_path"] = str(args.validation_data.relative_to(PROJECT_ROOT))
    comparison["test_dataset_path"] = str(args.test_data.relative_to(PROJECT_ROOT))
    comparison["threshold_selection"] = "per-model, per-cloud F1-maximizing thresholds selected on validation windows only"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_comparison_plot(results_dir, comparison)
    output = results_dir / "model_comparison.json"
    output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
