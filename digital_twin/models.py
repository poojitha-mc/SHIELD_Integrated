"""Validated contracts returned by the Digital Twin simulator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TwinResult(BaseModel):
    """Immutable before/after proposal tied to one exact topology snapshot."""

    target: str
    action: Literal["MICRO_SEGMENT", "ISOLATE", "MONITOR", "REVOKE_CREDENTIAL"]
    affected_nodes: list[str]
    blast_radius: float = Field(ge=0.0, le=1.0)
    blast_radius_level: Literal["LOW", "MEDIUM", "HIGH"]
    service_disruption: float = Field(ge=0.0, le=1.0)
    disruption_level: Literal["LOW", "MEDIUM", "HIGH"]
    safety_status: Literal["SAFE TO EXECUTE", "REVIEW REQUIRED", "UNSAFE"]
    proposal_id: str
    removed_edges: list[tuple[str, str]] = Field(default_factory=list)
    before_fingerprint: str
    after_fingerprint: str
    review_reason: str
    predicted_recovery: str
    before_state: dict[str, Any]
    after_state: dict[str, Any]
