"""Pydantic contracts for detection, risk assessment, and containment output."""

from __future__ import annotations

from enum import Enum
import math
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ContractModel(BaseModel):
    """Base model configured to ignore harmless extra model-provider fields."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)


class TelemetryRecord(ContractModel):
    """One normalized NHI telemetry observation supplied to the LSTM."""

    nhi_id: str = Field(..., min_length=1)
    cloud: Literal["AWS", "Azure", "GCP"]
    request_count: int = Field(..., ge=0)
    failed_requests: int = Field(..., ge=0)
    data_volume: float = Field(..., ge=0)
    hour: int = Field(..., ge=0, le=23)
    privilege_level: float = Field(..., ge=0)
    geographic_variance: float = Field(..., ge=0)
    resource_id: Optional[str] = None


class AnomalyResult(ContractModel):
    """Normalized result returned by Person 1's federated LSTM inference."""

    nhi_id: str = Field(..., min_length=1)
    cloud_id: Literal["AWS", "Azure", "GCP"]
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    behavior_vector: List[float] = Field(..., min_length=8, max_length=8)
    classification_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, exclude=True
    )

    def __init__(self, **data):
        """Validate finite values in Person 1's fixed eight-feature vector."""
        super().__init__(**data)
        if len(self.behavior_vector) != 8 or any(
            not math.isfinite(float(value)) for value in self.behavior_vector
        ):
            raise ValueError("behavior_vector must contain exactly 8 finite values")


class RiskLevel(str, Enum):
    """Human-readable risk band used by policy and presentation layers."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RiskResult(ContractModel):
    """Component scores and the aggregate risk assessment for one NHI."""

    nhi_id: str = Field(..., min_length=1)
    cloud_id: Literal["AWS", "Azure", "GCP"]
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    structural_score: float = Field(..., ge=0.0, le=1.0)
    kl_score: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    anomaly_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, exclude=True
    )

    @property
    def behavioural_score(self) -> float:
        """Compatibility accessor for the dashboard's original spelling."""
        return self.anomaly_score

    @property
    def behavioral_score(self) -> float:
        """Compatibility accessor for US English dashboard consumers."""
        return self.anomaly_score


class NHI(ContractModel):
    """Dashboard summary of one non-human identity and its latest assessment."""

    nhi_id: str = Field(..., min_length=1)
    type: str
    cloud: str
    status: str
    containment_status: str = "ACTIVE"
    trust_level: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    last_activity: str
    current_action: str
    privilege: str = "LOW"
    resource_sensitivity: str = "MEDIUM"
    service_criticality: str = "MEDIUM"


class DecisionResult(ContractModel):
    """Policy enforcement and recommended response for a risk assessment."""

    policy_action: Literal["BLOCK", "ALLOW"]
    rl_action: Literal["MONITOR", "MICRO_SEGMENT", "ISOLATE", "REVOKE_CREDENTIAL"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    nhi_id: Optional[str] = None


class PipelineState(str, Enum):
    """Externally visible state of one orchestration pass."""

    IDLE = "IDLE"
    DETECTING = "DETECTING"
    ASSESSING_RISK = "ASSESSING_RISK"
    DECIDING = "DECIDING"
    SIMULATING = "SIMULATING"
    READY_TO_REMEDIATE = "READY_TO_REMEDIATE"
    REMEDIATING = "REMEDIATING"
    EXPLAINING = "EXPLAINING"
    AUDITING = "AUDITING"
    COMPLETE = "COMPLETE"
    ERROR = "ERROR"


class OrchestrationPayload(ContractModel):
    """Stable JSON payload for downstream UI and Digital Twin consumers."""

    state: PipelineState
    anomaly: AnomalyResult
    risk: RiskResult
    decision: DecisionResult
