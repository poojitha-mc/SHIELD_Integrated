"""Tests for the shared Part 1 anomaly interface."""
from dataclasses import fields
from pathlib import Path

import pandas as pd
import pytest

from detection.feature_engineering import FEATURE_NAMES
from detection.inference import AnomalyInference
from interfaces.anomaly import BEHAVIOR_FEATURES, AnomalyResult


ROOT = Path(__file__).resolve().parents[1]


def test_valid_result_preserves_identity_and_score() -> None:
    assert BEHAVIOR_FEATURES == FEATURE_NAMES
    vector = [0.0] * 8
    result = AnomalyResult(nhi_id="nhi_0001", cloud_id="AWS", anomaly_score=0.75, behavior_vector=vector)
    assert result.nhi_id == "nhi_0001"
    assert result.cloud_id == "AWS"
    assert result.anomaly_score == 0.75
    assert result.behavior_vector == tuple(vector)
    assert result.to_dict() == {
        "nhi_id": "nhi_0001",
        "cloud_id": "AWS",
        "anomaly_score": 0.75,
        "behavior_vector": vector,
    }
    assert [field.name for field in fields(result)] == ["nhi_id", "cloud_id", "anomaly_score", "behavior_vector"]


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_scores_are_rejected(score: float) -> None:
    with pytest.raises(ValueError, match="anomaly_score"):
        AnomalyResult(nhi_id="nhi_0001", cloud_id="AWS", anomaly_score=score, behavior_vector=[0.0] * 8)


def test_invalid_cloud_and_behavior_vectors_are_rejected() -> None:
    with pytest.raises(ValueError, match="cloud_id"):
        AnomalyResult(nhi_id="nhi_0001", cloud_id="aws", anomaly_score=0.5, behavior_vector=[0.0] * 8)
    with pytest.raises(ValueError, match="8 values"):
        AnomalyResult(nhi_id="nhi_0001", cloud_id="AWS", anomaly_score=0.5, behavior_vector=[0.0])
    with pytest.raises(ValueError, match="finite numbers"):
        AnomalyResult(nhi_id="nhi_0001", cloud_id="AWS", anomaly_score=0.5, behavior_vector=[float("nan")] + [0.0] * 7)


def test_real_inference_output_can_be_shared_as_anomaly_result() -> None:
    telemetry = pd.read_csv(ROOT / "data" / "raw" / "multicloud_nhi_telemetry.csv")
    records = telemetry.query("nhi_id == 'nhi_0001'").iloc[3:13].to_dict("records")
    inference = AnomalyInference(ROOT / "models" / "federated_global_lstm.pt", 0.900985062122345)
    detection = inference.predict(records)
    shared = AnomalyResult(
        nhi_id=detection["nhi_id"],
        cloud_id=detection["cloud_id"],
        anomaly_score=detection["anomaly_score"],
        behavior_vector=detection["behavior_vector"],
    )
    assert shared.nhi_id == "nhi_0001"
    assert shared.cloud_id == "AWS"
    assert 0.0 <= shared.anomaly_score <= 1.0
    assert len(shared.behavior_vector) == 8
