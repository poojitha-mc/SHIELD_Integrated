"""Select a validation threshold and evaluate the federated LSTM on frozen test windows."""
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
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from detection.anomaly_detector import SequenceDataset, load_checkpoint
from detection.feature_engineering import FEATURE_NAMES, PROJECT_ROOT


def calculate_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float | np.ndarray) -> dict[str, Any]:
    if np.isscalar(threshold):
        predictions = (scores >= float(threshold)).astype(int)
        reported_threshold: float | str = float(threshold)
    else:
        thresholds = np.asarray(threshold, dtype=float)
        if thresholds.shape != scores.shape:
            raise ValueError("Per-window thresholds must align with the score array.")
        predictions = (scores >= thresholds).astype(int)
        reported_threshold = "per-cloud validation thresholds"
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "confusion_matrix": matrix.tolist(),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "normal_support": int((labels == 0).sum()),
        "anomalous_support": int((labels == 1).sum()),
        "decision_threshold": reported_threshold,
    }


def select_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Choose the F1 cutoff using validation scores only."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    index = int(np.nanargmax(f1_values))
    return float(thresholds[index]), float(f1_values[index])


def select_cloud_thresholds(scores: np.ndarray, labels: np.ndarray,
                            cloud_ids: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """Select a separate F1 threshold for each cloud using validation windows."""
    if len(scores) != len(labels) or len(labels) != len(cloud_ids):
        raise ValueError("Scores, labels, and cloud IDs must have the same number of windows.")
    thresholds: dict[str, float] = {}
    validation_f1: dict[str, float] = {}
    for cloud in sorted(np.unique(cloud_ids).tolist()):
        selected, f1 = select_f1_threshold(scores[cloud_ids == cloud], labels[cloud_ids == cloud])
        thresholds[cloud] = selected
        validation_f1[cloud] = f1
    return thresholds, validation_f1


def apply_cloud_thresholds(cloud_ids: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """Expand cloud-level cutoffs into a cutoff aligned with each window."""
    missing = sorted(set(cloud_ids.tolist()).difference(thresholds))
    if missing:
        raise ValueError(f"No validation threshold is available for clouds: {missing}")
    return np.asarray([thresholds[cloud] for cloud in cloud_ids], dtype=float)


def score_model(model: torch.nn.Module, features: np.ndarray, batch_size: int,
                device: torch.device) -> np.ndarray:
    """Score a feature tensor without using its labels."""
    loader = DataLoader(SequenceDataset(features, np.zeros(len(features), dtype=np.float32)),
                        batch_size=batch_size, shuffle=False)
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for sequences, _ in loader:
            scores.append(model.predict_scores(sequences.to(device)).cpu().numpy())
    return np.concatenate(scores)


def load_frozen_test_set(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as artifact:
        features = np.asarray(artifact["features"], dtype=np.float32)
        labels = np.asarray(artifact["labels"], dtype=np.int64)
    return features, labels


def load_frozen_cloud_ids(path: Path) -> np.ndarray:
    """Load cloud labels aligned with the frozen feature windows."""
    with np.load(path, allow_pickle=False) as artifact:
        return np.asarray(artifact["cloud_ids"], dtype=str)


def calculate_metrics_by_cloud(scores: np.ndarray, labels: np.ndarray, cloud_ids: np.ndarray,
                               threshold: float) -> dict[str, dict[str, Any]]:
    """Calculate the same test metrics separately for each cloud."""
    if len(scores) != len(labels) or len(labels) != len(cloud_ids):
        raise ValueError("Scores, labels, and cloud IDs must have the same number of windows.")
    return {
        cloud: calculate_metrics(scores[cloud_ids == cloud], labels[cloud_ids == cloud], threshold)
        for cloud in sorted(np.unique(cloud_ids).tolist())
    }


def save_evaluation_plots(results_dir: Path, labels: np.ndarray, scores: np.ndarray,
                          thresholds: float | np.ndarray) -> None:
    if np.isscalar(thresholds):
        predictions = (scores >= float(thresholds)).astype(int)
    else:
        predictions = (scores >= np.asarray(thresholds, dtype=float)).astype(int)
    figure, axis = plt.subplots()
    ConfusionMatrixDisplay(confusion_matrix(labels, predictions, labels=[0, 1]),
                           display_labels=["normal", "anomalous"]).plot(ax=axis, colorbar=False)
    axis.set_title("Federated global LSTM test confusion matrix")
    figure.tight_layout()
    figure.savefig(results_dir / "federated_test_confusion_matrix.png", dpi=150)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    figure, axis = plt.subplots()
    axis.plot(false_positive_rate, true_positive_rate)
    axis.plot([0, 1], [0, 1], "--")
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             title="Federated global LSTM test ROC curve")
    figure.tight_layout()
    figure.savefig(results_dir / "federated_test_roc_curve.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "federated_global_lstm.pt")
    parser.add_argument("--validation-data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "validation_windows.npz")
    parser.add_argument("--test-data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "test_windows.npz")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    validation_features, validation_labels = load_frozen_test_set(args.validation_data)
    validation_cloud_ids = load_frozen_cloud_ids(args.validation_data)
    features, labels = load_frozen_test_set(args.test_data)
    cloud_ids = load_frozen_cloud_ids(args.test_data)
    if features.ndim != 3 or features.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected frozen test features shaped (batch, sequence, {len(FEATURE_NAMES)}); received {features.shape}.")
    for name, values in (("validation", validation_features), ("test", features)):
        if values.ndim != 3 or values.shape[-1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected frozen {name} features shaped (batch, sequence, {len(FEATURE_NAMES)}); received {values.shape}.")
        if values.shape[1] != int(checkpoint["sequence_length"]):
            raise ValueError(f"Frozen {name} sequence length does not match the federated checkpoint contract.")
    if checkpoint["feature_order"] != list(FEATURE_NAMES):
        raise ValueError("Frozen test feature order does not match the federated checkpoint contract.")

    batch_size = int(config["lstm_training"]["batch_size"])
    validation_scores = score_model(model, validation_features, batch_size, device)
    global_threshold, global_validation_f1 = select_f1_threshold(validation_scores, validation_labels)
    thresholds_by_cloud, validation_f1_by_cloud = select_cloud_thresholds(
        validation_scores, validation_labels, validation_cloud_ids
    )
    test_thresholds = apply_cloud_thresholds(cloud_ids, thresholds_by_cloud)
    anomaly_scores = score_model(model, features, batch_size, device)
    test_metrics = calculate_metrics(anomaly_scores, labels, test_thresholds)
    global_threshold_test_metrics = calculate_metrics(anomaly_scores, labels, global_threshold)
    per_cloud_metrics = {
        cloud: calculate_metrics(anomaly_scores[cloud_ids == cloud], labels[cloud_ids == cloud], threshold)
        for cloud, threshold in thresholds_by_cloud.items()
    }
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_evaluation_plots(results_dir, labels, anomaly_scores, test_thresholds)
    report = {
        "checkpoint_path": str(args.checkpoint.relative_to(PROJECT_ROOT)),
        "validation_dataset_path": str(args.validation_data.relative_to(PROJECT_ROOT)),
        "test_dataset_path": str(args.test_data.relative_to(PROJECT_ROOT)),
        "preprocessing_contract": "frozen validation_windows.npz for threshold selection and test_windows.npz for final scoring",
        "threshold_source": str(args.validation_data.relative_to(PROJECT_ROOT)),
        "global_validation_threshold": global_threshold,
        "global_validation_f1_at_threshold": global_validation_f1,
        "decision_thresholds_by_cloud": thresholds_by_cloud,
        "validation_f1_by_cloud": validation_f1_by_cloud,
        "python_device": str(device),
        "pytorch_version": torch.__version__,
        "window_count": len(labels),
        "test_metrics": test_metrics,
        "test_metrics_global_threshold": global_threshold_test_metrics,
        "per_cloud_test_metrics": per_cloud_metrics,
    }
    output_path = results_dir / "federated_test_metrics.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
