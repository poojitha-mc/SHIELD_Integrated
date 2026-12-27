"""Train discrete SAC from a configurable containment-outcome simulator.

The reward tables are assumptions for experimentation, not measured business
costs. Review them with the security and service owners before using a trained
policy to influence live containment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from detection.anomaly_detector import load_checkpoint
from graph.inference import GraphSAGEScorer
from rl.sac_agent import ACTIONS, DiscreteSAC, Transition
from services.risk_engine import RiskEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def train(
    windows_path: Path,
    lstm_path: Path,
    config_path: Path,
    output_path: Path,
    graph_path: Path | None = None,
    updates: int = 3000,
) -> dict[str, float]:
    """Fit the policy on labeled windows using the configured reward simulator."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rl_config = config["rl_training"]
    if tuple(rl_config.get("action_order", ACTIONS)) != ACTIONS:
        raise ValueError(f"config.yaml action_order must match {ACTIONS}")
    reward_config = rl_config["reward_by_label"]
    reward_table = {
        0: np.asarray(reward_config["normal"], dtype=np.float32),
        1: np.asarray(reward_config["anomalous"], dtype=np.float32),
    }
    if any(values.shape != (len(ACTIONS),) for values in reward_table.values()):
        raise ValueError(f"Each reward row must have {len(ACTIONS)} entries in action order {ACTIONS}")

    arrays = np.load(windows_path)
    features = torch.as_tensor(arrays["features"], dtype=torch.float32)
    labels = arrays["labels"].astype(np.int64)
    nhi_ids = arrays["nhi_ids"].astype(str)
    model, _ = load_checkpoint(lstm_path, "cpu")
    model.eval()
    with torch.no_grad():
        anomaly_scores = torch.cat([
            model.predict_scores(batch).cpu()
            for batch in features.split(512)
        ]).numpy()

    graph_scores = {nhi_id: 0.2 for nhi_id in set(nhi_ids)}
    if graph_path is not None and graph_path.is_file():
        graph_model = GraphSAGEScorer(graph_path)
        graph_scores = {nhi_id: graph_model.score(nhi_id) for nhi_id in set(nhi_ids)}

    risk_engine = RiskEngine()
    observations = []
    for index, window in enumerate(features.numpy()):
        behavior = window.mean(axis=0).astype(np.float32)
        structural = graph_scores[nhi_ids[index]]
        kl_score = risk_engine._normalized_kl_score(behavior)
        risk_score = risk_engine.combine_scores(
            float(anomaly_scores[index]), float(structural), float(kl_score)
        )
        observations.append(np.asarray([
            anomaly_scores[index], structural, kl_score, risk_score, *behavior
        ], dtype=np.float32))

    agent = DiscreteSAC(state_size=12, action_count=len(ACTIONS))
    rng = np.random.default_rng(42)
    for state, label in zip(observations, labels):
        action = int(rng.integers(len(ACTIONS)))
        agent.remember(Transition(
            state=state,
            action=action,
            reward=float(reward_table[int(label)][action]),
            next_state=state,
            done=1.0,
        ))
    losses = []
    for _ in range(updates):
        result = agent.train_step(batch_size=128)
        if result:
            losses.append(result["actor_loss"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(output_path))
    return {
        "training_windows": float(len(observations)),
        "policy_updates": float(updates),
        "mean_actor_loss": float(np.mean(losses)) if losses else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=PROJECT_ROOT / "data/processed/train_windows.npz")
    parser.add_argument("--lstm", type=Path, default=PROJECT_ROOT / "models/federated_global_lstm.pt")
    parser.add_argument("--graphsage", type=Path, default=PROJECT_ROOT / "models/graphsage.pt")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/sac_containment.pt")
    parser.add_argument("--updates", type=int, default=3000)
    args = parser.parse_args()
    graph_path = args.graphsage if args.graphsage.is_file() else None
    print(train(args.windows, args.lstm, args.config, args.output, graph_path, args.updates))


if __name__ == "__main__":
    main()
