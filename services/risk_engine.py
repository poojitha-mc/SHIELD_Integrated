"""Aggregate federated anomaly evidence with structural and KL risk signals."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from models import AnomalyResult, RiskLevel, RiskResult


class RiskEngine:
    """Calculate bounded aggregate risk from LSTM, graph, and behavior signals.

    ``structural_score`` is supplied by GraphSAGE; the configured baseline is
    used only when no trained graph checkpoint is installed. ``kl_score`` is
    normalized KL divergence from a uniform feature-evidence distribution.
    Because Person 1's vector is standardized feature data rather than a
    probability distribution, this KL score measures concentration of unusual
    feature evidence, not divergence from a learned normal-behavior density.
    """

    def __init__(
        self,
        structural_baseline: float = 0.2,
        anomaly_weight: float = 0.75,
        structural_weight: float = 0.15,
        kl_weight: float = 0.10,
        low_threshold: float = 0.35,
        high_threshold: float = 0.7,
    ) -> None:
        if not 0.0 <= structural_baseline <= 1.0:
            raise ValueError("structural_baseline must be between 0 and 1")
        weights = (anomaly_weight, structural_weight, kl_weight)
        if any(weight < 0 for weight in weights) or not math.isclose(sum(weights), 1.0):
            raise ValueError("Risk weights must be non-negative and sum to 1")
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("Risk thresholds must satisfy 0 <= low < high <= 1")
        self.structural_baseline = structural_baseline
        self.anomaly_weight = anomaly_weight
        self.structural_weight = structural_weight
        self.kl_weight = kl_weight
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def assess(
        self,
        anomaly: AnomalyResult,
        structural_score: Optional[float] = None,
    ) -> RiskResult:
        """Produce component scores, aggregate risk, and a risk band."""
        structural = self.structural_baseline if structural_score is None else structural_score
        if not 0.0 <= structural <= 1.0:
            raise ValueError("structural_score must be between 0 and 1")
        kl_score = self._normalized_kl_score(anomaly.behavior_vector)
        risk_score = self.combine_scores(anomaly.anomaly_score, structural, kl_score)
        level = (
            RiskLevel.HIGH
            if risk_score >= self.high_threshold
            else RiskLevel.MEDIUM
            if risk_score >= self.low_threshold
            else RiskLevel.LOW
        )
        return RiskResult(
            nhi_id=anomaly.nhi_id,
            cloud_id=anomaly.cloud_id,
            anomaly_score=anomaly.anomaly_score,
            structural_score=structural,
            kl_score=kl_score,
            risk_score=risk_score,
            risk_level=level,
            anomaly_threshold=anomaly.classification_threshold,
        )

    def combine_scores(
        self, anomaly_score: float, structural_score: float, kl_score: float
    ) -> float:
        """Combine normalized component scores using this engine's weights."""
        components = (anomaly_score, structural_score, kl_score)
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in components):
            raise ValueError("Risk component scores must be finite values between 0 and 1")
        return (
            self.anomaly_weight * anomaly_score
            + self.structural_weight * structural_score
            + self.kl_weight * kl_score
        )

    @staticmethod
    def _normalized_kl_score(vector: Sequence[float]) -> float:
        """Measure divergence from uniform behavior, normalized to [0, 1].

        Absolute standardized feature magnitudes are softmax-normalized into a
        distribution over the eight features, then compared with uniform mass.
        A value near one means the evidence is concentrated in a few features;
        zero means evidence is evenly distributed. This is intentionally not
        described as a normal-versus-observed distribution test.
        """
        if len(vector) == 0:
            return 0.0
        values = [float(value) for value in vector]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("behavior_vector values must be finite")
        count = len(values)
        magnitudes = [abs(value) for value in values]
        maximum = max(magnitudes)
        exps = [math.exp(value - maximum) for value in magnitudes]
        total = sum(exps)
        probabilities = [value / total for value in exps]
        divergence = sum(p * math.log(p * count) for p in probabilities if p > 0)
        return min(1.0, max(0.0, divergence / math.log(count))) if count > 1 else 0.0
