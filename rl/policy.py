"""Inference adapter that plugs the trained discrete SAC policy into decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from models import RiskResult
from .sac_agent import ACTIONS, Actor


class SACContainmentPolicy:
    """Deterministic SAC action selector implementing DecisionEngine's interface."""

    def __init__(self, checkpoint_path: Path, device: str = "cpu") -> None:
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if tuple(checkpoint["actions"]) != ACTIONS:
            raise ValueError("SAC checkpoint action order does not match the application")
        self.actor = Actor(checkpoint["state_size"], checkpoint["action_count"]).to(self.device)
        self.actor.load_state_dict(checkpoint["actor_state"])
        self.actor.eval()

    @torch.no_grad()
    def select_action(self, risk: RiskResult, behavior_vector: Sequence[float]) -> str:
        """Choose an action from component risk scores and scaled behavior."""
        action, _ = self.select_action_with_confidence(risk, behavior_vector)
        return action

    @torch.no_grad()
    def select_action_with_confidence(
        self, risk: RiskResult, behavior_vector: Sequence[float]
    ) -> tuple[str, float]:
        """Return the modal action and its policy probability (uncalibrated)."""
        probabilities = self.action_probabilities(risk, behavior_vector)
        action = max(probabilities, key=probabilities.get)
        return action, probabilities[action]

    @torch.no_grad()
    def action_probabilities(
        self, risk: RiskResult, behavior_vector: Sequence[float]
    ) -> dict[str, float]:
        """Return the actor's probability for each supported SAC action."""
        state = np.asarray([
            risk.anomaly_score,
            risk.structural_score,
            risk.kl_score,
            risk.risk_score,
            *behavior_vector,
        ], dtype=np.float32)
        if state.shape != (12,):
            raise ValueError(f"SAC expects 12 observations; received {state.shape}")
        tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
        probabilities = self.actor(tensor)[0]
        return {action: float(probabilities[index].item()) for index, action in enumerate(ACTIONS)}
