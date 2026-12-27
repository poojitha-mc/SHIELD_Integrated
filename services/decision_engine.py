"""Zero Trust guardrails and pluggable containment action selection."""

from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence

from models import DecisionResult, RiskLevel, RiskResult


class ActionPolicy(Protocol):
    """Interface implemented by the discrete SAC containment adapter."""

    def select_action(self, risk: RiskResult, behavior_vector: Sequence[float]) -> str:
        """Choose a supported containment recommendation."""


class DecisionEngine:
    """Apply hard policy thresholds and select a containment recommendation.

    When a trained SAC policy is supplied, it recommends the response action.
    The separate BLOCK/ALLOW rule remains a deterministic Zero Trust guard.
    """

    ACTIONS = {"MONITOR", "MICRO_SEGMENT", "ISOLATE", "REVOKE_CREDENTIAL"}

    def __init__(
        self,
        block_threshold: float = 0.85,
        anomaly_block_threshold: float = 0.95,
        isolate_threshold: float = 0.7,
        revoke_threshold: float = 0.95,
        action_policy: Optional[ActionPolicy] = None,
    ) -> None:
        if not 0.0 <= block_threshold <= 1.0:
            raise ValueError("block_threshold must be between 0 and 1")
        if not 0.0 <= anomaly_block_threshold <= 1.0:
            raise ValueError("anomaly_block_threshold must be between 0 and 1")
        if not 0.0 <= isolate_threshold <= 1.0:
            raise ValueError("isolate_threshold must be between 0 and 1")
        if not 0.0 <= revoke_threshold <= 1.0:
            raise ValueError("revoke_threshold must be between 0 and 1")
        self.block_threshold = block_threshold
        self.anomaly_block_threshold = anomaly_block_threshold
        self.isolate_threshold = isolate_threshold
        self.revoke_threshold = revoke_threshold
        self.action_policy = action_policy

    def decide(self, risk: RiskResult, behavior_vector: Sequence[float]) -> DecisionResult:
        """Return the hard Zero Trust action and recommended response."""
        policy_action = self.policy_diagnostics(risk)["action"]
        policy_confidence = None
        if self.action_policy is not None:
            select_with_confidence = getattr(self.action_policy, "select_action_with_confidence", None)
            if select_with_confidence is not None:
                rl_action, policy_confidence = select_with_confidence(risk, behavior_vector)
            else:
                rl_action = self.action_policy.select_action(risk, behavior_vector)
            if rl_action not in self.ACTIONS:
                raise ValueError(f"Containment policy returned unsupported action: {rl_action}")
        elif risk.risk_score >= self.revoke_threshold:
            rl_action = "REVOKE_CREDENTIAL"
        elif risk.risk_score >= self.isolate_threshold or risk.risk_level == RiskLevel.HIGH:
            rl_action = "ISOLATE"
        elif risk.risk_level == RiskLevel.MEDIUM:
            rl_action = "MICRO_SEGMENT"
        else:
            rl_action = "MONITOR"

        # Confidence increases with distance from the nearest policy boundary.
        distance_to_boundary = min(
            abs(risk.risk_score - self.block_threshold),
            abs(risk.risk_score - self.isolate_threshold),
        )
        confidence = (
            float(policy_confidence)
            if policy_confidence is not None
            else min(0.99, 0.5 + 2.0 * distance_to_boundary)
        )
        return DecisionResult(
            policy_action=policy_action,
            rl_action=rl_action,
            confidence=confidence,
        )

    def policy_diagnostics(self, risk: RiskResult) -> dict[str, Any]:
        """Explain the deterministic Zero Trust checks for a risk result."""
        anomaly_threshold = (
            risk.anomaly_threshold
            if risk.anomaly_threshold is not None
            else self.anomaly_block_threshold
        )
        risk_block = risk.risk_score >= self.block_threshold
        anomaly_block = risk.anomaly_score >= anomaly_threshold
        reasons = []
        if risk_block:
            reasons.append("Aggregate risk reached the configured BLOCK threshold.")
        if anomaly_block:
            reasons.append("LSTM anomaly score reached the cloud validation threshold.")
        return {
            "action": "BLOCK" if risk_block or anomaly_block else "ALLOW",
            "risk_score": risk.risk_score,
            "risk_threshold": self.block_threshold,
            "risk_threshold_met": risk_block,
            "anomaly_score": risk.anomaly_score,
            "anomaly_threshold": anomaly_threshold,
            "anomaly_threshold_met": anomaly_block,
            "block_reasons": reasons,
        }
