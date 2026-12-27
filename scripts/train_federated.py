"""Run the local AWS/Azure/GCP SHIELD federated-learning simulation."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from detection.anomaly_detector import LSTMAnomalyDetector
from detection.feature_engineering import FEATURE_NAMES, PROJECT_ROOT
from federated.server import FederatedServer
from federated.simulation import prepare_federated_clients


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / "multicloud_nhi_telemetry.csv")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["reproducibility"]["seed"])
    federated = config["federated"]
    training = config["lstm_training"]
    model_config = config["model"]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    initial_model = LSTMAnomalyDetector(input_size=len(FEATURE_NAMES), hidden_size=int(model_config["hidden_size"]),
                                        num_layers=int(model_config["num_layers"]), dropout=float(model_config["dropout"]))
    start = time.perf_counter()
    clients, pipeline = prepare_federated_clients(
        args.input, list(federated["cloud_nodes"]), initial_model, int(model_config["sequence_length"]),
        float(config["feature_engineering"]["train_ratio"]), float(config["feature_engineering"]["validation_ratio"]),
        int(training["batch_size"]), float(training["learning_rate"]), device, seed,
    )
    server = FederatedServer(initial_model, clients, int(federated["local_epochs"]), device)
    history = server.train(int(federated["rounds"]))
    duration = time.perf_counter() - start
    model_path = PROJECT_ROOT / "models" / "federated_global_lstm.pt"
    metadata = {
        "feature_order": list(pipeline.feature_names), "sequence_length": int(model_config["sequence_length"]),
        "seed": seed, "federated_rounds": int(federated["rounds"]), "local_epochs": int(federated["local_epochs"]),
        "client_names": list(federated["cloud_nodes"]), "training_config": training,
        "preprocessing": {"imputation_values": dict(pipeline.imputation_values), "scaler_means": dict(pipeline.scaler_means), "scaler_stds": dict(pipeline.scaler_stds)},
        "training_history": [result.__dict__ for result in history],
    }
    server.save_global_checkpoint(model_path, metadata)
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot([result.round_number for result in history], [result.aggregate_loss for result in history], marker="o")
    axis.set(xlabel="Federated round", ylabel="Weighted local BCE loss", title="Federated LSTM training loss")
    figure.tight_layout(); figure.savefig(results_dir / "federated_training_loss.png", dpi=150); plt.close(figure)
    report = {
        "rounds": int(federated["rounds"]), "participating_clients": list(federated["cloud_nodes"]),
        "local_epochs": int(federated["local_epochs"]), "training_duration_seconds": duration,
        "final_model_path": str(model_path.relative_to(PROJECT_ROOT)), "device": str(device),
        "configuration": config, "per_round": [result.__dict__ for result in history],
    }
    (results_dir / "federated_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()