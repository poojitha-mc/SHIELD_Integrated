"""Train, validate, and evaluate the standalone SHIELD LSTM anomaly detector."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from detection.anomaly_detector import LSTMAnomalyDetector, SequenceDataset, load_checkpoint, save_checkpoint
from detection.feature_engineering import PROJECT_ROOT, run_feature_pipeline


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch; deterministic mode favours reproducibility."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(SequenceDataset(features, labels), batch_size=batch_size, shuffle=shuffle)


def run_epoch(model: LSTMAnomalyDetector, loader: DataLoader, criterion: nn.Module, device: torch.device, optimizer: Adam | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Run either a training epoch (optimizer given) or an evaluation epoch."""
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []; logits: list[np.ndarray] = []; labels: list[np.ndarray] = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for sequences, targets in loader:
            sequences, targets = sequences.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            output = model(sequences)
            loss = criterion(output, targets)
            if training:
                loss.backward(); optimizer.step()
            losses.append(float(loss.item()) * len(targets))
            logits.append(output.detach().cpu().numpy())
            labels.append(targets.detach().cpu().numpy())
    return sum(losses) / len(loader.dataset), np.concatenate(logits), np.concatenate(labels).astype(int)


def select_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Choose the score cutoff that maximises F1 using validation data only."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    index = int(np.nanargmax(f1_values))
    return float(thresholds[index]), float(f1_values[index])


def metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels, predictions)), "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)), "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)), "confusion_matrix": matrix.tolist(),
        "false_positives": int(matrix[0, 1]), "false_negatives": int(matrix[1, 0]),
        "normal_support": int((labels == 0).sum()), "anomalous_support": int((labels == 1).sum()),
    }


def save_plots(results_dir: Path, history: dict[str, list[float]], labels: np.ndarray, scores: np.ndarray, threshold: float) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(); axis.plot(history["train_loss"], label="train"); axis.plot(history["validation_loss"], label="validation")
    axis.set(xlabel="Epoch", ylabel="BCEWithLogitsLoss", title="LSTM training and validation loss"); axis.legend(); figure.tight_layout(); figure.savefig(results_dir / "lstm_loss.png", dpi=150); plt.close(figure)
    predictions = (scores >= threshold).astype(int); figure, axis = plt.subplots(); ConfusionMatrixDisplay(confusion_matrix(labels, predictions, labels=[0, 1]), display_labels=["normal", "anomalous"]).plot(ax=axis, colorbar=False)
    axis.set_title("Held-out test confusion matrix"); figure.tight_layout(); figure.savefig(results_dir / "lstm_confusion_matrix.png", dpi=150); plt.close(figure)
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores); figure, axis = plt.subplots(); axis.plot(false_positive_rate, true_positive_rate); axis.plot([0, 1], [0, 1], "--")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out test ROC curve"); figure.tight_layout(); figure.savefig(results_dir / "lstm_roc_curve.png", dpi=150); plt.close(figure)
    precision, recall, _ = precision_recall_curve(labels, scores); figure, axis = plt.subplots(); axis.plot(recall, precision)
    axis.set(xlabel="Recall", ylabel="Precision", title="Held-out test precision-recall curve"); figure.tight_layout(); figure.savefig(results_dir / "lstm_precision_recall_curve.png", dpi=150); plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / "multicloud_nhi_telemetry.csv")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")); seed = int(config["reproducibility"]["seed"]); options = config["lstm_training"]
    set_seed(seed); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = run_feature_pipeline(args.input, config["model"]["sequence_length"], config["feature_engineering"]["train_ratio"], config["feature_engineering"]["validation_ratio"])
    train, validation, test = (pipeline.sequences[name] for name in ("train", "validation", "test"))
    train_loader = make_loader(train.features, train.labels, options["batch_size"], True); validation_loader = make_loader(validation.features, validation.labels, options["batch_size"], False); test_loader = make_loader(test.features, test.labels, options["batch_size"], False)
    model = LSTMAnomalyDetector(input_size=len(pipeline.feature_names), hidden_size=config["model"]["hidden_size"], num_layers=config["model"]["num_layers"], dropout=config["model"]["dropout"]).to(device)
    criterion = nn.BCEWithLogitsLoss(); optimizer = Adam(model.parameters(), lr=float(options["learning_rate"]))
    checkpoint_path = PROJECT_ROOT / "models" / "standalone_lstm_best.pt"; history = {"train_loss": [], "validation_loss": []}; best_loss = float("inf"); remaining_patience = int(options["early_stopping_patience"]); start = time.perf_counter()
    metadata = {"feature_order": list(pipeline.feature_names), "sequence_length": config["model"]["sequence_length"], "seed": seed, "training_config": options, "preprocessing": {"imputation_values": dict(pipeline.imputation_values), "scaler_means": dict(pipeline.scaler_means), "scaler_stds": dict(pipeline.scaler_stds)}}
    for epoch in range(1, int(options["max_epochs"]) + 1):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer); validation_loss, _, _ = run_epoch(model, validation_loader, criterion, device)
        history["train_loss"].append(train_loss); history["validation_loss"].append(validation_loss)
        print(f"epoch={epoch} train_loss={train_loss:.6f} validation_loss={validation_loss:.6f}")
        if validation_loss < best_loss:
            best_loss, remaining_patience = validation_loss, int(options["early_stopping_patience"])
            save_checkpoint(checkpoint_path, model, {**metadata, "best_epoch": epoch, "best_validation_loss": best_loss})
        else:
            remaining_patience -= 1
            if remaining_patience == 0:
                print("Early stopping: validation loss did not improve within patience."); break
    duration = time.perf_counter() - start
    model, saved = load_checkpoint(checkpoint_path, device); _, validation_logits, validation_labels = run_epoch(model, validation_loader, criterion, device)
    threshold, validation_f1 = select_f1_threshold(torch.sigmoid(torch.from_numpy(validation_logits)).numpy(), validation_labels)
    # Test data is accessed only here, after the checkpoint and threshold are frozen.
    _, test_logits, test_labels = run_epoch(model, test_loader, criterion, device); test_scores = torch.sigmoid(torch.from_numpy(test_logits)).numpy(); test_metrics = metrics(test_scores, test_labels, threshold)
    results_dir = PROJECT_ROOT / "results"; save_plots(results_dir, history, test_labels, test_scores, threshold)
    test_score_records = {"nhi_id": test.nhi_ids, "cloud_id": test.cloud_ids, "window_end_timestamp": test.end_timestamps.astype(str), "true_label": test_labels, "anomaly_score": test_scores, "predicted_label": (test_scores >= threshold).astype(int)}
    import pandas as pd
    pd.DataFrame(test_score_records).to_csv(results_dir / "lstm_test_scores.csv", index=False)
    report = {"python_device": str(device), "pytorch_version": torch.__version__, "duration_seconds": duration, "window_counts": {"train": len(train.labels), "validation": len(validation.labels), "test": len(test.labels)}, "window_label_counts": {"train": {str(key): int(value) for key, value in zip(*np.unique(train.labels, return_counts=True))}, "validation": {str(key): int(value) for key, value in zip(*np.unique(validation.labels, return_counts=True))}, "test": {str(key): int(value) for key, value in zip(*np.unique(test.labels, return_counts=True))}}, "best_epoch": saved["best_epoch"], "best_validation_loss": saved["best_validation_loss"], "validation_threshold": threshold, "validation_f1_at_threshold": validation_f1, "test_metrics": test_metrics, "history": history}
    (results_dir / "lstm_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
