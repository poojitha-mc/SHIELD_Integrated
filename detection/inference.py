"""Inference API for the trained SHIELD federated global LSTM."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from detection.anomaly_detector import LSTMAnomalyDetector, load_checkpoint
from detection.feature_engineering import FEATURE_NAMES, RAW_FEATURES, TelemetryPreprocessor
from interfaces.anomaly import CLOUD_IDS, AnomalyResult


class AnomalyInference:
    """Preprocess and classify one complete behavioural window."""

    def __init__(self, checkpoint_path: Path, threshold: float | Mapping[str, float],
                 device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.model, self.checkpoint = load_checkpoint(checkpoint_path, self.device)
        if isinstance(threshold, Mapping):
            if set(threshold) != set(CLOUD_IDS):
                raise ValueError(f"Per-cloud thresholds must be provided for {CLOUD_IDS}.")
            self.thresholds = {cloud: self._validate_threshold(threshold[cloud]) for cloud in CLOUD_IDS}
        else:
            self.thresholds = None
            self.threshold = self._validate_threshold(threshold)
        self.feature_order = tuple(self.checkpoint.get("feature_order", ()))
        self.sequence_length = int(self.checkpoint.get("sequence_length", 0))
        self._validate_checkpoint_contract()
        preprocessing = self.checkpoint.get("preprocessing")
        if not isinstance(preprocessing, Mapping):
            raise ValueError("Checkpoint is missing preprocessing statistics.")
        self.preprocessor = TelemetryPreprocessor()
        self.preprocessor.imputation_values = dict(preprocessing["imputation_values"])
        self.preprocessor.means = dict(preprocessing["scaler_means"])
        self.preprocessor.stds = dict(preprocessing["scaler_stds"])
        self.preprocessor._fitted = True

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        value = float(threshold)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("threshold must be finite and in [0, 1].")
        return value

    def _threshold_for(self, cloud_id: str) -> float:
        if self.thresholds is None:
            return self.threshold
        try:
            return self.thresholds[cloud_id]
        except KeyError as error:
            raise ValueError(f"No anomaly threshold is configured for cloud {cloud_id!r}.") from error

    def _validate_checkpoint_contract(self) -> None:
        if self.feature_order != FEATURE_NAMES:
            raise ValueError("Checkpoint feature order is incompatible with the SHIELD feature contract.")
        if self.sequence_length < 1:
            raise ValueError("Checkpoint has no valid sequence length.")
        if int(self.model.config["input_size"]) != len(self.feature_order):
            raise ValueError("Checkpoint input dimension does not match its feature order.")

    def _prepare(self, records: Sequence[Mapping[str, Any]]) -> tuple[pd.DataFrame, str, str, str | None]:
        if len(records) != self.sequence_length:
            raise ValueError(f"Expected exactly {self.sequence_length} records; received {len(records)}.")
        frame = pd.DataFrame(records).copy()
        required = set(RAW_FEATURES) | {"nhi_id", "cloud"}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"Inference records are missing required fields: {missing}")
        for feature in RAW_FEATURES:
            if frame[feature].isna().any():
                raise ValueError(f"Inference records are missing required fields: [{feature!r}]")
            numeric = pd.to_numeric(frame[feature], errors="coerce")
            if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError(f"Inference feature {feature!r} contains invalid numeric values.")
            frame[feature] = numeric
        if frame["nhi_id"].isna().any() or frame["cloud"].isna().any():
            raise ValueError("nhi_id and cloud must be present for every inference record.")
        nhi_ids = frame["nhi_id"].astype(str).unique()
        clouds = frame["cloud"].astype(str).unique()
        if len(nhi_ids) != 1 or len(clouds) != 1:
            raise ValueError("All inference records must belong to one NHI and one cloud.")
        transformed = self.preprocessor.transform(frame)
        columns = [f"feature_{name}" for name in self.feature_order]
        values = transformed.loc[:, columns].to_numpy(dtype=np.float32)
        if values.shape != (self.sequence_length, len(self.feature_order)) or not np.isfinite(values).all():
            raise ValueError("Preprocessed inference features have an incompatible dimension or invalid values.")
        patterns = frame["anomaly_pattern"].dropna().astype(str).unique() if "anomaly_pattern" in frame else []
        pattern = str(patterns[-1]) if len(patterns) else None
        return transformed, str(nhi_ids[0]), str(clouds[0]), pattern

    def predict(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return an anomaly decision from behavioural features only."""
        transformed, nhi_id, cloud, pattern = self._prepare(records)
        columns = [f"feature_{name}" for name in self.feature_order]
        values = transformed.loc[:, columns].to_numpy(dtype=np.float32)
        tensor = torch.from_numpy(values).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            score = float(self.model.predict_scores(tensor).item())
        threshold = self._threshold_for(cloud)
        shared_result = AnomalyResult(
            nhi_id=nhi_id,
            cloud_id=cloud,
            anomaly_score=score,
            behavior_vector=tuple(float(value) for value in values.mean(axis=0)),
        ).to_dict()
        result: dict[str, Any] = {
            **shared_result,
            "threshold": threshold,
            "prediction": int(score >= threshold),
            "prediction_label": "ANOMALOUS" if score >= threshold else "NORMAL",
        }
        if pattern is not None:
            result["behaviour_pattern"] = pattern
        return result
