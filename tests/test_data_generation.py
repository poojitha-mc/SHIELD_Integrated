"""Contract tests for the synthetic telemetry milestone."""
from scripts.generate_data import CLOUDS, REQUIRED_COLUMNS, generate_telemetry, validate_frame


def config(seed: int) -> dict:
    return {"reproducibility": {"seed": seed}, "data": {"total_events": 300, "total_nhis": 12, "anomaly_ratio": 0.1, "start_timestamp": "2026-01-01T00:00:00Z"}}


def test_contract() -> None:
    frame = generate_telemetry(config(7)); validate_frame(frame)
    assert len(frame) == 300 and set(frame.cloud) == set(CLOUDS)
    assert set(REQUIRED_COLUMNS).issubset(frame) and frame.nhi_id.nunique() == 12
    assert set(frame.nhi_type) == {"api_key", "service_account", "cicd_pipeline"}
    assert frame.label.isin([0, 1]).all()


def test_seed_is_reproducible() -> None:
    assert generate_telemetry(config(11)).equals(generate_telemetry(config(11)))
