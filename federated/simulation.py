"""Prepare cloud-local windows for the local federated simulation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from detection.anomaly_detector import LSTMAnomalyDetector
from detection.feature_engineering import FeaturePipelineResult, run_feature_pipeline
from federated.client import FederatedClient


def prepare_federated_clients(raw_path: Path, clouds: list[str], model: LSTMAnomalyDetector,
                              sequence_length: int, train_ratio: float, validation_ratio: float,
                              batch_size: int, learning_rate: float, device: torch.device | str,
                              seed: int) -> tuple[list[FederatedClient], FeaturePipelineResult]:
    """Create clients from cloud-partitioned training windows without sharing raw records."""
    pipeline = run_feature_pipeline(raw_path, sequence_length, train_ratio, validation_ratio)
    train = pipeline.sequences["train"]
    clients: list[FederatedClient] = []
    for index, cloud in enumerate(clouds):
        mask = train.cloud_ids == cloud
        clients.append(FederatedClient(
            cloud=cloud, features=train.features[mask], labels=train.labels[mask],
            model=deepcopy(model), batch_size=batch_size, learning_rate=learning_rate,
            device=device, seed=seed + index,
        ))
    return clients, pipeline