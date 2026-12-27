"""Run SHIELD inference on a deterministic window from generated telemetry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from detection.feature_engineering import PROJECT_ROOT
from detection.inference import AnomalyInference


def load_threshold(metrics_path: Path) -> float | dict[str, float]:
    """Read the decision threshold from a training or evaluation report."""
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    if "decision_thresholds_by_cloud" in report:
        return {str(cloud): float(value) for cloud, value in report["decision_thresholds_by_cloud"].items()}
    if "test_metrics" in report:
        return float(report["test_metrics"]["decision_threshold"])
    return float(report["validation_threshold"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / "multicloud_nhi_telemetry.csv")
    parser.add_argument("--nhi-id", default="nhi_0001")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "federated_global_lstm.pt")
    parser.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "results" / "federated_test_metrics.json")
    args = parser.parse_args()
    records = __import__("pandas").read_csv(args.input).query("nhi_id == @args.nhi_id").iloc[args.start:args.start + 10].to_dict("records")
    if len(records) != 10:
        raise ValueError(f"Could not select 10 records for {args.nhi_id!r} starting at {args.start}.")
    threshold = load_threshold(args.metrics)
    result = AnomalyInference(args.checkpoint, threshold, torch.device("cpu")).predict(records)
    print("SHIELD Anomaly Detection")
    print("------------------------")
    print(f"NHI: {result['nhi_id']}")
    print(f"Cloud: {result['cloud_id']}")
    print(f"Anomaly Score: {result['anomaly_score']:.4f}")
    print(f"Threshold: {result['threshold']:.4f}")
    print(f"Decision: {result['prediction_label']}")
    if "behaviour_pattern" in result:
        print(f"Behaviour pattern: {result['behaviour_pattern']}")


if __name__ == "__main__":
    main()
