"""Run the complete S.H.I.E.L.D. pipeline on one CSV telemetry window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from services.orchestration import ShieldOrchestrator

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data/raw/multicloud_nhi_telemetry.csv")
    parser.add_argument("--nhi-id", default="nhi_0001")
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    frame = pd.read_csv(args.input, parse_dates=["timestamp"])
    frame = frame.loc[frame["nhi_id"] == args.nhi_id].sort_values("timestamp")
    records = frame.iloc[args.start : args.start + 10].drop(columns=["timestamp"], errors="ignore")
    if len(records) != 10:
        raise ValueError(f"Could not find 10 records for {args.nhi_id!r} at offset {args.start}")
    payload = ShieldOrchestrator().run(args.nhi_id, records.to_dict(orient="records"))
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
