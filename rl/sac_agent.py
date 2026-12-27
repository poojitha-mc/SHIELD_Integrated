"""Discrete Soft Actor-Critic agent for contextual containment decisions."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np
import torch
from torch import nn

ACTIONS = ("MONITOR", "MICRO_SEGMENT", "ISOLATE", "REVOKE_CREDENTIAL")


class Actor(nn.Module):
    """Categorical policy over the four discrete containment actions."""

    def __init__(self, state_size: int, action_count: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_count),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.network(state), dim=-1)


class Critic(nn.Module):
    """State-value estimates for every discrete action."""

    def __init__(self, state_size: int, action_count: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_count),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


@dataclass
class Transition:
    """One simulated response outcome used for SAC learning."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: float


class DiscreteSAC:
    """Twin-critic discrete SAC with an automatically tuned entropy weight."""

    def __init__(
        self,
        state_size: int = 12,
        action_count: int = len(ACTIONS),
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.actor = Actor(state_size, action_count).to(self.device)
        self.critic1 = Critic(state_size, action_count).to(self.device)
        self.critic2 = Critic(state_size, action_count).to(self.device)
        self.target1 = Critic(state_size, action_count).to(self.device)
        self.target2 = Critic(state_size, action_count).to(self.device)
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=learning_rate)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=learning_rate)
        self.log_alpha = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        self.target_entropy = 0.98 * np.log(action_count)
        self.replay: Deque[Transition] = deque(maxlen=100_000)
        self.state_size = state_size
        self.action_count = action_count

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Sample an action during training or select the mode for inference."""
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)
        probabilities = self.actor(tensor)
        if deterministic:
            return int(probabilities.argmax(dim=-1).item())
        return int(torch.distributions.Categorical(probabilities).sample().item())

    def remember(self, transition: Transition) -> None:
        self.replay.append(transition)

    def train_step(self, batch_size: int = 128) -> dict[str, float]:
        """Update actor, twin critics, and entropy temperature from replay."""
        if len(self.replay) < batch_size:
            return {}
        batch = random.sample(self.replay, batch_size)
        states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor([t.action for t in batch], dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor([t.reward for t in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([t.done for t in batch], dtype=torch.float32, device=self.device).unsqueeze(1)

        with torch.no_grad():
            next_pi = self.actor(next_states).clamp_min(1e-8)
            next_log_pi = next_pi.log()
            next_q = torch.minimum(self.target1(next_states), self.target2(next_states))
            next_value = (next_pi * (next_q - self.alpha.detach() * next_log_pi)).sum(dim=1, keepdim=True)
            target_q = rewards + (1.0 - dones) * self.gamma * next_value

        q1 = self.critic1(states).gather(1, actions)
        q2 = self.critic2(states).gather(1, actions)
        loss1, loss2 = nn.functional.mse_loss(q1, target_q), nn.functional.mse_loss(q2, target_q)
        self.critic1_optimizer.zero_grad(); loss1.backward(); self.critic1_optimizer.step()
        self.critic2_optimizer.zero_grad(); loss2.backward(); self.critic2_optimizer.step()

        probabilities = self.actor(states).clamp_min(1e-8)
        log_probabilities = probabilities.log()
        min_q = torch.minimum(self.critic1(states), self.critic2(states)).detach()
        actor_loss = (probabilities * (self.alpha.detach() * log_probabilities - min_q)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad(); actor_loss.backward(); self.actor_optimizer.step()

        entropy = -(probabilities.detach() * log_probabilities.detach()).sum(dim=1)
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(); alpha_loss.backward(); self.alpha_optimizer.step()
        self._soft_update(self.target1, self.critic1)
        self._soft_update(self.target2, self.critic2)
        return {"critic1_loss": float(loss1.item()), "critic2_loss": float(loss2.item()), "actor_loss": float(actor_loss.item())}

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - self.tau).add_(source_param.data, alpha=self.tau)

    def save(self, path: str) -> None:
        torch.save({"actor_state": self.actor.state_dict(), "state_size": self.state_size,
                    "action_count": self.action_count, "actions": ACTIONS}, path)
