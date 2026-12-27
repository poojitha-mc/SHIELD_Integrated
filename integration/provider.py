"""Telemetry-backed adapter for Person 1's federated LSTM inference contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import pandas as pd

from detection.inference import AnomalyInference
from models import AnomalyResult, TelemetryRecord
from scripts.detect_anomaly import load_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RealDataProvider:
    """Validate telemetry, load trained artifacts, and score chronological windows.

    The checked-in demo data is synthetic, but every result is produced by the
    trained federated LSTM rather than fixed mock values. Callers may provide a
    list of ten records directly or select a window from the bundled CSV.
    """

    def __init__(
        self,
        project_root: Union[str, Path] = PROJECT_ROOT,
        checkpoint_path: Optional[Union[str, Path]] = None,
        metrics_path: Optional[Union[str, Path]] = None,
        telemetry_path: Optional[Union[str, Path]] = None,
        inference: Optional[Any] = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else self.project_root / "models/federated_global_lstm.pt"
        self.metrics_path = Path(metrics_path) if metrics_path else self.project_root / "results/federated_test_metrics.json"
        self.telemetry_path = Path(telemetry_path) if telemetry_path else self.project_root / "data/raw/multicloud_nhi_telemetry.csv"
        self.frame: Optional[pd.DataFrame] = None
        if self.telemetry_path.is_file():
            self.frame = pd.read_csv(self.telemetry_path, parse_dates=["timestamp"])
            required = {"nhi_id", "cloud", "timestamp"}
            if required.difference(self.frame.columns):
                raise ValueError(f"Telemetry file is missing columns: {sorted(required.difference(self.frame.columns))}")
            self.frame = self.frame.sort_values(["nhi_id", "timestamp"], kind="mergesort").reset_index(drop=True)
        if inference is not None:
            self.inference = inference
        else:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"Federated LSTM checkpoint not found: {self.checkpoint_path}")
            if not self.metrics_path.is_file():
                raise FileNotFoundError(f"Federated validation threshold report not found: {self.metrics_path}")
            self.inference = AnomalyInference(self.checkpoint_path, load_threshold(self.metrics_path))

    def nhi_ids(self) -> list[str]:
        """List identities available in the bundled or configured telemetry."""
        if self.frame is None:
            return []
        return sorted(self.frame["nhi_id"].astype(str).unique().tolist())

    def load_window(self, nhi_id: str, start: int = 0) -> list[dict[str, Any]]:
        """Return ten records in oldest-to-newest order for a selected NHI."""
        if self.frame is None:
            raise RuntimeError("No telemetry CSV is loaded; provide records to the API.")
        if start < 0:
            raise ValueError("start must be zero or greater")
        rows = self.frame.loc[self.frame["nhi_id"].astype(str) == nhi_id].sort_values("timestamp", kind="mergesort")
        window = rows.iloc[start : start + 10]
        if len(window) != 10:
            raise ValueError(f"Expected ten available events for {nhi_id!r} at offset {start}; found {len(window)}.")
        return window.drop(columns=["timestamp"], errors="ignore").to_dict(orient="records")

    def identity_metadata(self, nhi_id: str) -> dict[str, str]:
        """Return stable descriptive metadata derived from the telemetry sample."""
        if self.frame is None:
            raise RuntimeError("No telemetry metadata is available.")
        rows = self.frame.loc[self.frame["nhi_id"].astype(str) == nhi_id]
        if rows.empty:
            raise KeyError(f"Unknown NHI: {nhi_id}")
        row = rows.iloc[0]
        privilege = float(rows["privilege_level"].mean()) if "privilege_level" in rows else 1.0
        nhi_type = str(row.get("nhi_type", "service_account")).replace("_", " ").title()
        return {
            "cloud": str(row["cloud"]),
            "type": nhi_type,
            "privilege": "HIGH" if privilege >= 4 else "MEDIUM" if privilege >= 2 else "LOW",
        }

    def anomaly(
        self,
        nhi_id: str,
        records: Optional[Sequence[Union[TelemetryRecord, Dict[str, Any]]]] = None,
        start: int = 0,
    ) -> AnomalyResult:
        """Score exactly ten records belonging to one NHI and one cloud."""
        if not nhi_id:
            raise ValueError("nhi_id must not be empty")
        supplied = records if records is not None else self.load_window(nhi_id, start)
        if len(supplied) != 10:
            raise ValueError(f"Expected exactly 10 chronological records; received {len(supplied)}")
        validated = [record if isinstance(record, TelemetryRecord) else TelemetryRecord(**record) for record in supplied]
        if any(record.nhi_id != nhi_id for record in validated):
            raise ValueError("Every telemetry record must belong to the requested nhi_id")
        clouds = {record.cloud for record in validated}
        if len(clouds) != 1:
            raise ValueError("Every telemetry record must belong to the same cloud")

        raw = self.inference.predict([record.model_dump() for record in validated])
        result = AnomalyResult(
            nhi_id=raw["nhi_id"],
            cloud_id=raw["cloud_id"],
            anomaly_score=raw["anomaly_score"],
            behavior_vector=raw["behavior_vector"],
            classification_threshold=raw.get("threshold"),
        )
        if result.nhi_id != nhi_id or result.cloud_id not in clouds:
            raise ValueError("Inference result identity or cloud does not match telemetry")
        return result
