"""Leakage-safe numerical features and rolling windows for NHI telemetry."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FEATURES = (
    "request_count", "failed_requests", "data_volume", "hour",
    "privilege_level", "geographic_variance",
)
DERIVED_FEATURES = ("failed_request_ratio", "data_per_request")
FEATURE_NAMES = RAW_FEATURES + DERIVED_FEATURES
REQUIRED_METADATA = ("timestamp", "cloud", "nhi_id", "label")


@dataclass(frozen=True)
class SequenceSet:
    """One split's model-ready window tensor and last-event metadata."""

    features: np.ndarray
    labels: np.ndarray
    nhi_ids: np.ndarray
    cloud_ids: np.ndarray
    end_timestamps: np.ndarray


@dataclass(frozen=True)
class FeaturePipelineResult:
    """All chronological splits and their rolling windows."""

    transformed_splits: Mapping[str, pd.DataFrame]
    sequences: Mapping[str, SequenceSet]
    feature_names: tuple[str, ...]
    imputation_values: Mapping[str, float]
    scaler_means: Mapping[str, float]
    scaler_stds: Mapping[str, float]


def load_raw_telemetry(path: Path) -> pd.DataFrame:
    """Load, validate, and stably sort raw records by identity and time."""
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    missing = set(RAW_FEATURES + REQUIRED_METADATA).difference(frame.columns)
    if missing:
        raise ValueError(f"Raw telemetry is missing columns: {sorted(missing)}")
    # Mergesort keeps source order when two events have the same timestamp.
    return frame.sort_values(["nhi_id", "timestamp"], kind="mergesort").reset_index(drop=True)


def chronological_split(
    frame: pd.DataFrame, train_ratio: float = 0.70, validation_ratio: float = 0.15
) -> dict[str, pd.DataFrame]:
    """Split every NHI's history into past/train, then validation, then test.

    Splitting each NHI separately prevents a long-lived identity from being
    absent from a later split while preserving the direction of time.
    """
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("Split ratios must be positive and leave room for a test split.")
    parts: dict[str, list[pd.DataFrame]] = {"train": [], "validation": [], "test": []}
    for _, group in frame.groupby("nhi_id", sort=False):
        ordered = group.sort_values("timestamp", kind="mergesort")
        total = len(ordered)
        train_end, validation_end = int(total * train_ratio), int(total * (train_ratio + validation_ratio))
        if train_end < 1 or validation_end <= train_end or validation_end >= total:
            raise ValueError(f"NHI {ordered['nhi_id'].iloc[0]} has too few events for the requested split.")
        parts["train"].append(ordered.iloc[:train_end])
        parts["validation"].append(ordered.iloc[train_end:validation_end])
        parts["test"].append(ordered.iloc[validation_end:])
    return {
        name: pd.concat(groups, ignore_index=True).sort_values(["nhi_id", "timestamp"], kind="mergesort").reset_index(drop=True)
        for name, groups in parts.items()
    }


class TelemetryPreprocessor:
    """Impute and standardise features using training data only.

    Standardisation computes ``(value - training_mean) / training_std``.
    Validation/test values are transformed with these same training statistics;
    they never influence the fitted values.
    """

    def __init__(self) -> None:
        self.imputation_values: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self._fitted = False

    @staticmethod
    def _engineer(frame: pd.DataFrame, fill_values: Mapping[str, float] | None = None) -> pd.DataFrame:
        result = frame.copy()
        for feature in RAW_FEATURES:
            result[feature] = pd.to_numeric(result[feature], errors="coerce")
            if fill_values is not None:
                result[feature] = result[feature].fillna(fill_values[feature])
        denominator = result["request_count"].clip(lower=1)
        result["failed_request_ratio"] = result["failed_requests"] / denominator
        result["data_per_request"] = result["data_volume"] / denominator
        return result

    def fit(self, train_frame: pd.DataFrame) -> "TelemetryPreprocessor":
        numeric = train_frame.loc[:, RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
        self.imputation_values = {name: float(numeric[name].median()) for name in RAW_FEATURES}
        engineered = self._engineer(train_frame, self.imputation_values)
        self.means = {name: float(engineered[name].mean()) for name in FEATURE_NAMES}
        self.stds = {
            name: max(float(engineered[name].std(ddof=0)), 1e-8) for name in FEATURE_NAMES
        }
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit on training telemetry before transform.")
        result = self._engineer(frame, self.imputation_values)
        for name in FEATURE_NAMES:
            result[f"feature_{name}"] = (result[name] - self.means[name]) / self.stds[name]
        return result


def create_rolling_windows(transformed_frame: pd.DataFrame, sequence_length: int) -> SequenceSet:
    """Create overlapping, single-NHI windows of shape (batch, length, features).

    A window label is 1 when at least one event inside it is anomalous. The
    label is retained only for the later supervised model; no model is trained
    here.
    """
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2.")
    columns = [f"feature_{name}" for name in FEATURE_NAMES]
    windows: list[np.ndarray] = []
    labels: list[int] = []
    nhi_ids: list[str] = []
    cloud_ids: list[str] = []
    end_times: list[np.datetime64] = []
    for nhi_id, group in transformed_frame.groupby("nhi_id", sort=False):
        ordered = group.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        values = ordered.loc[:, columns].to_numpy(dtype=np.float32)
        for start in range(0, len(ordered) - sequence_length + 1):
            end = start + sequence_length
            windows.append(values[start:end])
            labels.append(int(ordered.loc[start:end - 1, "label"].max()))
            nhi_ids.append(str(nhi_id))
            cloud_ids.append(str(ordered.loc[end - 1, "cloud"]))
            end_times.append(ordered.loc[end - 1, "timestamp"].to_datetime64())
    if not windows:
        raise ValueError("No rolling windows: every NHI needs at least sequence_length events per split.")
    return SequenceSet(
        features=np.stack(windows), labels=np.asarray(labels, dtype=np.int64),
        nhi_ids=np.asarray(nhi_ids), cloud_ids=np.asarray(cloud_ids),
        end_timestamps=np.asarray(end_times),
    )


def run_feature_pipeline(
    raw_path: Path, sequence_length: int = 10, train_ratio: float = 0.70, validation_ratio: float = 0.15
) -> FeaturePipelineResult:
    """Run the complete no-leakage feature and window pipeline in memory."""
    raw = load_raw_telemetry(raw_path)
    splits = chronological_split(raw, train_ratio, validation_ratio)
    preprocessor = TelemetryPreprocessor().fit(splits["train"])
    transformed = {name: preprocessor.transform(split) for name, split in splits.items()}
    sequences = {name: create_rolling_windows(split, sequence_length) for name, split in transformed.items()}
    return FeaturePipelineResult(
        transformed_splits=transformed, sequences=sequences, feature_names=FEATURE_NAMES,
        imputation_values=preprocessor.imputation_values, scaler_means=preprocessor.means,
        scaler_stds=preprocessor.stds,
    )


def save_pipeline_result(result: FeaturePipelineResult, output_dir: Path) -> None:
    """Persist transformed split tables and compact NumPy window artefacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in result.transformed_splits.items():
        frame.to_csv(output_dir / f"{name}_features.csv", index=False)
    for name, sequence_set in result.sequences.items():
        np.savez_compressed(output_dir / f"{name}_windows.npz", features=sequence_set.features,
                            labels=sequence_set.labels, nhi_ids=sequence_set.nhi_ids,
                            cloud_ids=sequence_set.cloud_ids, end_timestamps=sequence_set.end_timestamps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / "multicloud_nhi_telemetry.csv")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "processed")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    options = config["feature_engineering"]
    result = run_feature_pipeline(args.input, config["model"]["sequence_length"], options["train_ratio"], options["validation_ratio"])
    save_pipeline_result(result, args.output)
    print("Feature order:", list(result.feature_names))
    for name, sequence_set in result.sequences.items():
        print(f"{name}: rows={len(result.transformed_splits[name])}, tensor_shape={sequence_set.features.shape}, anomalous_windows={int(sequence_set.labels.sum())}")


if __name__ == "__main__":
    main()
