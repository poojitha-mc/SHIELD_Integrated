"""Tests for chronological, leakage-safe NHI feature windows."""
from __future__ import annotations

import numpy as np
import pandas as pd

from detection.feature_engineering import (
    FEATURE_NAMES,
    TelemetryPreprocessor,
    chronological_split,
    create_rolling_windows,
)


def raw_frame() -> pd.DataFrame:
    rows = []
    for nhi_id in ("nhi_a", "nhi_b"):
        for index in range(10):
            rows.append({
                "timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=index),
                "cloud": "AWS", "nhi_id": nhi_id, "label": int(index == 8),
                "request_count": 10 + index, "failed_requests": index % 2,
                "data_volume": 100 + index, "hour": index, "privilege_level": 2,
                "geographic_variance": 0.1,
            })
    return pd.DataFrame(rows)


def test_chronological_split_keeps_each_nhi_in_time_order() -> None:
    splits = chronological_split(raw_frame(), train_ratio=0.6, validation_ratio=0.2)
    assert {name: len(part) for name, part in splits.items()} == {"train": 12, "validation": 4, "test": 4}
    for nhi_id in ("nhi_a", "nhi_b"):
        assert splits["train"].query("nhi_id == @nhi_id").timestamp.max() < splits["validation"].query("nhi_id == @nhi_id").timestamp.min()
        assert splits["validation"].query("nhi_id == @nhi_id").timestamp.max() < splits["test"].query("nhi_id == @nhi_id").timestamp.min()


def test_scaler_is_fitted_only_on_training_data() -> None:
    splits = chronological_split(raw_frame(), train_ratio=0.6, validation_ratio=0.2)
    processor = TelemetryPreprocessor().fit(splits["train"])
    train = processor.transform(splits["train"])
    validation = processor.transform(splits["validation"])
    assert abs(train["feature_request_count"].mean()) < 1e-6
    assert processor.means["request_count"] == 12.5
    assert validation["feature_request_count"].mean() > 2.0


def test_rolling_windows_are_single_nhi_tensors() -> None:
    frame = raw_frame()
    processor = TelemetryPreprocessor().fit(frame)
    transformed = processor.transform(frame)
    windows = create_rolling_windows(transformed, sequence_length=3)
    assert windows.features.shape == (16, 3, len(FEATURE_NAMES))
    assert windows.features.dtype == np.float32
    assert set(windows.nhi_ids) == {"nhi_a", "nhi_b"}
    assert windows.labels.max() == 1
