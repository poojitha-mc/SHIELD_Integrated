"""Shared Part 1 anomaly output contract."""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence


CLOUD_IDS = ("AWS", "Azure", "GCP")
BEHAVIOR_FEATURES = (
    "request_count",
    "failed_requests",
    "data_volume",
    "hour",
    "privilege_level",
    "geographic_variance",
    "failed_request_ratio",
    "data_per_request",
)


@dataclass(frozen=True)
class AnomalyResult:
    """Identity-level anomaly score and summary behaviour vector."""

    nhi_id: str
    cloud_id: str
    anomaly_score: float
    behavior_vector: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.nhi_id, str) or not self.nhi_id:
            raise ValueError("nhi_id must be a non-empty string.")
        if not isinstance(self.cloud_id, str) or self.cloud_id not in CLOUD_IDS:
            raise ValueError(f"cloud_id must be one of {CLOUD_IDS}.")
        if not isinstance(self.anomaly_score, (int, float)) or isinstance(self.anomaly_score, bool):
            raise ValueError("anomaly_score must be a numeric value in [0, 1].")
        if not math.isfinite(float(self.anomaly_score)) or not 0.0 <= float(self.anomaly_score) <= 1.0:
            raise ValueError("anomaly_score must be in [0, 1].")
        if not isinstance(self.behavior_vector, Sequence) or isinstance(self.behavior_vector, (str, bytes)):
            raise ValueError("behavior_vector must contain 8 finite numeric values.")
        if len(self.behavior_vector) != len(BEHAVIOR_FEATURES):
            raise ValueError(f"behavior_vector must contain {len(BEHAVIOR_FEATURES)} values in the documented feature order.")
        vector: list[float] = []
        for value in self.behavior_vector:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError("behavior_vector values must be finite numbers.")
            vector.append(float(value))
        object.__setattr__(self, "behavior_vector", tuple(vector))

    def to_dict(self) -> dict[str, object]:
        """Serialize the shared contract using JSON-friendly field values."""
        return {
            "nhi_id": self.nhi_id,
            "cloud_id": self.cloud_id,
            "anomaly_score": float(self.anomaly_score),
            "behavior_vector": list(self.behavior_vector),
        }
