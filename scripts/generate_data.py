"""Generate deterministic, behaviourally structured synthetic NHI telemetry."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
CLOUDS = ("AWS", "Azure", "GCP")
NHI_TYPES = ("api_key", "service_account", "cicd_pipeline")
REQUIRED_COLUMNS = ("request_count", "failed_requests", "data_volume", "hour", "privilege_level", "geographic_variance")


@dataclass(frozen=True)
class NHIProfile:
    """Stable behavioural baseline for one synthetic non-human identity."""
    nhi_id: str
    cloud: str
    nhi_type: str
    request_baseline: float
    failure_rate: float
    data_baseline: float
    expected_hour: int
    privilege_level: int
    home_location: str


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    data = config["data"]
    if data["total_events"] < data["total_nhis"]:
        raise ValueError("total_events must be at least total_nhis")
    if not 0 < data["anomaly_ratio"] < 1:
        raise ValueError("anomaly_ratio must be between 0 and 1")
    return config


def _counts(total: int, groups: int) -> list[int]:
    base, remainder = divmod(total, groups)
    return [base + int(index < remainder) for index in range(groups)]


def build_profiles(total_nhis: int, rng: np.random.Generator) -> list[NHIProfile]:
    """Create realistic type-specific normal baselines across all clouds."""
    profiles: list[NHIProfile] = []
    defaults = {
        "api_key": (80, 0.025, 220, 13, 2),
        "service_account": (55, 0.012, 150, 10, 3),
        "cicd_pipeline": (120, 0.008, 320, 2, 2),
    }
    for index in range(total_nhis):
        nhi_type = NHI_TYPES[index % len(NHI_TYPES)]
        request, failure, volume, hour, privilege = defaults[nhi_type]
        profiles.append(NHIProfile(
            f"nhi_{index + 1:04d}", CLOUDS[index % len(CLOUDS)], nhi_type,
            max(5.0, float(rng.normal(request, request * 0.10))),
            max(0.002, float(rng.normal(failure, failure * 0.20))),
            max(20.0, float(rng.normal(volume, volume * 0.15))),
            int(np.clip(round(rng.normal(hour, 2)), 0, 23)), privilege,
            ("IN", "US", "DE")[index % 3],
        ))
    return profiles


def normal_record(profile: NHIProfile, timestamp: pd.Timestamp, rng: np.random.Generator) -> dict[str, Any]:
    """Create an event close to its identity's ordinary repeated pattern."""
    hour = int(np.clip(round(rng.normal(profile.expected_hour, 2)), 0, 23))
    request_count = max(1, int(rng.normal(profile.request_baseline, profile.request_baseline * 0.12)))
    return {
        "timestamp": timestamp + pd.Timedelta(hours=hour),
        "request_count": request_count,
        "failed_requests": int(rng.binomial(request_count, min(profile.failure_rate, 0.25))),
        "data_volume": round(max(1.0, float(rng.normal(profile.data_baseline, profile.data_baseline * 0.15))), 2),
        "hour": hour, "privilege_level": profile.privilege_level,
        "geographic_variance": round(float(np.clip(rng.normal(0.08, 0.04), 0, 1)), 3),
        "source_location": profile.home_location,
        "resource_id": f"{profile.cloud.lower()}-resource-{(int(profile.nhi_id[-4:]) % 20) + 1:02d}",
        "action": "automated_request", "authentication_method": "credential",
        "session_duration": round(max(1.0, float(rng.normal(18, 5))), 2),
        "connection_count": max(1, int(rng.normal(4, 1.2))),
        "anomaly_pattern": "normal", "label": 0,
    }


def anomalous_record(profile: NHIProfile, timestamp: pd.Timestamp, rng: np.random.Generator) -> dict[str, Any]:
    """Create safe simulated behavioural deviations, not a real attack."""
    record = normal_record(profile, timestamp, rng)
    pattern = str(rng.choice(["request_spike", "credential_failures", "off_hours_transfer", "geo_shift"]))
    if pattern == "request_spike":
        record["request_count"] = int(profile.request_baseline * rng.uniform(4, 7))
        record["connection_count"] = int(rng.integers(18, 36))
    elif pattern == "credential_failures":
        record["request_count"] = int(profile.request_baseline * rng.uniform(1.5, 2.5))
        record["failed_requests"] = int(record["request_count"] * rng.uniform(0.35, 0.70))
        record["authentication_method"] = "unexpected_credential_use"
    elif pattern == "off_hours_transfer":
        record["hour"] = int((profile.expected_hour + rng.integers(9, 15)) % 24)
        record["timestamp"] = timestamp + pd.Timedelta(hours=record["hour"])
        record["data_volume"] = round(profile.data_baseline * rng.uniform(5, 10), 2)
        record["session_duration"] = round(float(rng.uniform(45, 120)), 2)
    else:
        record["source_location"] = "unusual_region"
        record["geographic_variance"] = round(float(rng.uniform(0.75, 1.0)), 3)
        record["privilege_level"] = min(5, profile.privilege_level + 1)
    record.update(anomaly_pattern=pattern, label=1)
    return record


def generate_telemetry(config: dict[str, Any]) -> pd.DataFrame:
    """Generate labelled sequential events with fixed seed and no random labels."""
    seed = int(config["reproducibility"]["seed"])
    random.seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    data = config["data"]
    profiles = build_profiles(int(data["total_nhis"]), rng)
    start = pd.Timestamp(data["start_timestamp"])
    records: list[dict[str, Any]] = []
    for profile, event_count in zip(profiles, _counts(int(data["total_events"]), len(profiles))):
        for event_number in range(event_count):
            timestamp = start + pd.Timedelta(hours=event_number * 6 + int(rng.integers(0, 3)))
            record = anomalous_record(profile, timestamp, rng) if rng.random() < float(data["anomaly_ratio"]) else normal_record(profile, timestamp, rng)
            record.update(nhi_id=profile.nhi_id, nhi_type=profile.nhi_type, cloud=profile.cloud)
            records.append(record)
    columns = ["timestamp", "cloud", "nhi_id", "nhi_type", *REQUIRED_COLUMNS, "source_location", "resource_id", "action", "authentication_method", "session_duration", "connection_count", "anomaly_pattern", "label"]
    return pd.DataFrame(records).sort_values(["nhi_id", "timestamp"]).reset_index(drop=True)[columns]


def validate_frame(frame: pd.DataFrame) -> None:
    """Enforce the data contract before writing a dataset."""
    if set(REQUIRED_COLUMNS).difference(frame.columns) or set(CLOUDS).difference(frame["cloud"].unique()):
        raise ValueError("Missing required telemetry columns or cloud names")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any() or not frame["label"].isin([0, 1]).all():
        raise ValueError("Missing required values or invalid labels")


def write_outputs(frame: pd.DataFrame, config: dict[str, Any]) -> Path:
    raw_dir, generated_dir = PROJECT_ROOT / "data" / "raw", PROJECT_ROOT / "data" / "generated"
    raw_dir.mkdir(parents=True, exist_ok=True); generated_dir.mkdir(parents=True, exist_ok=True)
    combined = raw_dir / config["data"]["output_filename"]
    frame.to_csv(combined, index=False)
    for cloud in CLOUDS:
        frame[frame["cloud"] == cloud].to_csv(raw_dir / f"{cloud.lower()}_telemetry.csv", index=False)
    summary = {"seed": int(config["reproducibility"]["seed"]), "events": len(frame), "nhis": int(frame.nhi_id.nunique()),
               "cloud_counts": frame.cloud.value_counts().sort_index().astype(int).to_dict(),
               "nhi_type_counts": frame.nhi_type.value_counts().sort_index().astype(int).to_dict(),
               "label_counts": {str(k): int(v) for k, v in frame.label.value_counts().sort_index().items()},
               "required_columns": list(REQUIRED_COLUMNS)}
    (generated_dir / "telemetry_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)
    frame = generate_telemetry(config); validate_frame(frame)
    output = write_outputs(frame, config)
    print(f"Generated {len(frame):,} events for {frame.nhi_id.nunique()} NHIs: {output}")
    print("Cloud counts:", frame.cloud.value_counts().sort_index().to_dict())
    print("NHI type counts:", frame.nhi_type.value_counts().sort_index().to_dict())
    print("Label counts:", frame.label.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
