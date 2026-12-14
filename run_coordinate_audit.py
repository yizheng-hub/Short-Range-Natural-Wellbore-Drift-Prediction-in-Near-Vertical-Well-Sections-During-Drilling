"""Run the frozen physical coordinate-continuity audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from natural_drift.paths import PATHS
from natural_drift.coordinate_continuity import audit_coordinate_continuity


def read_table(path: str) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() == ".parquet":
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source, low_memory=False)
    raise ValueError("Input must be CSV or Parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinate-continuity audit")
    parser.add_argument("--endpoints", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--horizon", required=True, type=float)
    parser.add_argument("--output", default=PATHS["audit"])
    args = parser.parse_args()
    endpoints = read_table(args.endpoints)
    trajectory = read_table(args.trajectory)
    audit = audit_coordinate_continuity(endpoints, trajectory, args.horizon)
    output = endpoints[["well_id", "MD"]].join(audit)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    print(f"Audited {len(output):,} endpoint windows: {destination.resolve()}")


if __name__ == "__main__":
    main()
