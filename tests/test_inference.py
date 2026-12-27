"""Tests for the SHIELD federated inference API."""
import json
from pathlib import Path

import pandas as pd
import pytest

from detection.feature_engineering import RAW_FEATURES
from detection.inference import AnomalyInference
from scripts.detect_anomaly import load_threshold


ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.900985062122345


def records(start: int = 0, count: int = 10) -> list[dict]:
    frame = pd.read_csv(ROOT / "data" / "raw" / "multicloud_nhi_telemetry.csv")
    return frame.query("nhi_id == 'nhi_0001'").iloc[start:start + count].to_dict("records")


@pytest.fixture
def engine() -> AnomalyInference:
    return AnomalyInference(ROOT / "models" / "federated_global_lstm.pt", THRESHOLD)


def test_checkpoint_loads_successfully(engine: AnomalyInference) -> None:
    assert engine.model.config["input_size"] == 8 and engine.sequence_length == 10


def test_valid_window_produces_score(engine: AnomalyInference) -> None:
    result = engine.predict(records())
    assert 0.0 <= result["anomaly_score"] <= 1.0
    assert result["cloud_id"] == "AWS"
    assert len(result["behavior_vector"]) == 8
    assert all(isinstance(value, float) for value in result["behavior_vector"])


def test_threshold_and_both_decisions_work(engine: AnomalyInference) -> None:
    normal = engine.predict(records(3))
    anomalous = engine.predict(records(0))
    assert normal["prediction"] == int(normal["anomaly_score"] >= THRESHOLD)
    assert anomalous["prediction"] == int(anomalous["anomaly_score"] >= THRESHOLD)
    assert normal["prediction_label"] == "NORMAL"
    assert anomalous["prediction_label"] == "ANOMALOUS"


def test_cloud_specific_threshold_is_used_for_the_record_cloud() -> None:
    thresholds = {"AWS": 0.1, "Azure": 0.2, "GCP": 0.3}
    inference = AnomalyInference(ROOT / "models" / "federated_global_lstm.pt", thresholds)
    result = inference.predict(records())
    assert result["threshold"] == thresholds["AWS"]


def test_inference_rejects_incorrect_length_and_missing_features(engine: AnomalyInference) -> None:
    with pytest.raises(ValueError, match="exactly 10"):
        engine.predict(records(count=9))
    incomplete = records()
    del incomplete[0]["request_count"]
    with pytest.raises(ValueError, match="missing required fields"):
        engine.predict(incomplete)


def test_labels_and_patterns_are_not_model_features(engine: AnomalyInference) -> None:
    base = records()
    with_metadata = [dict(record, label=1, anomaly_pattern="context_only") for record in base]
    without_metadata = [{key: value for key, value in record.items() if key not in {"label", "anomaly_pattern"}} for record in base]
    assert engine.predict(with_metadata)["anomaly_score"] == engine.predict(without_metadata)["anomaly_score"]
    assert engine.predict(with_metadata)["behaviour_pattern"] == "context_only"


def test_invalid_numeric_values_are_rejected(engine: AnomalyInference) -> None:
    invalid = records()
    invalid[0]["data_volume"] = "not-a-number"
    with pytest.raises(ValueError, match="invalid numeric"):
        engine.predict(invalid)


def test_cli_reads_federated_threshold_from_evaluation_report(tmp_path: Path) -> None:
    metrics_path = tmp_path / "federated_metrics.json"
    metrics_path.write_text(
        '{"decision_thresholds_by_cloud": {"AWS": 0.1, "Azure": 0.2, "GCP": 0.3}}',
        encoding="utf-8",
    )
    assert load_threshold(metrics_path) == {"AWS": 0.1, "Azure": 0.2, "GCP": 0.3}
