"""Run the frozen 23-feature nested residual model on anonymous prepared data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from natural_drift.constants import HORIZONS_M, PRIMARY_FEATURES
from natural_drift.paths import PATHS
from natural_drift.coordinate_continuity import audit_coordinate_continuity
from natural_drift.modeling import ModelConfig, fit_nested_residual_oof


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fivefold whole-well nested residual forecasting."
    )
    parser.add_argument("--input", required=True, help="Prepared endpoint CSV or Parquet file")
    parser.add_argument("--output-dir", help="Save all modeling files together in this directory")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(HORIZONS_M),
        choices=HORIZONS_M,
    )
    parser.add_argument(
        "--trajectory",
        help="Optional audited-reference 1 m trajectory CSV or Parquet file",
    )
    parser.add_argument(
        "--accept-preaudited-input",
        action="store_true",
        help="Confirm that cohort, coordinate and source-row audits were completed upstream",
    )
    return parser.parse_args()


def read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() == ".parquet":
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source, low_memory=False)
    raise ValueError("Input must be CSV or Parquet")


def main() -> None:
    args = parse_args()
    data = read_table(args.input)
    trajectory = read_table(args.trajectory) if args.trajectory else None
    if trajectory is None and not args.accept_preaudited_input:
        raise ValueError(
            "Provide --trajectory for the coordinate audit or explicitly pass "
            "--accept-preaudited-input after verifying the upstream cohort."
        )
    if "prediction_time_causal_valid" in data.columns:
        causal = data["prediction_time_causal_valid"].astype(bool)
        if not causal.all():
            raise ValueError(
                f"Input contains {(~causal).sum()} rows that fail the causal feature audit"
            )
    elif not args.accept_preaudited_input:
        raise ValueError(
            "Input lacks prediction_time_causal_valid; build features with "
            "natural_drift.causal_features or pass --accept-preaudited-input."
        )

    missing_features = set(PRIMARY_FEATURES).difference(data.columns)
    if missing_features:
        raise ValueError(f"Input is missing primary features: {sorted(missing_features)}")
    output_dir = Path(args.output_dir) if args.output_dir else PATHS["modeling"]
    predictions = output_dir if args.output_dir else PATHS["predictions"]
    predictions.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    all_weights = []

    for horizon in args.horizons:
        target_columns = [f"delta_XE_{horizon}m", f"delta_YN_{horizon}m"]
        missing_targets = set(target_columns).difference(data.columns)
        if missing_targets:
            raise ValueError(f"Input is missing targets: {sorted(missing_targets)}")
        eligible = data[target_columns].notna().all(axis=1)
        horizon_data = data.loc[eligible].copy()
        if trajectory is not None:
            audit = audit_coordinate_continuity(
                horizon_data[["well_id", "MD"]], trajectory, horizon_m=horizon
            )
            horizon_data = horizon_data.loc[
                audit["coordinate_window_physically_continuous"]
            ].copy()
        oof, weights, metrics = fit_nested_residual_oof(
            horizon_data,
            horizon_m=horizon,
            config=ModelConfig(),
        )
        oof.to_csv(predictions / f"oof_predictions_{horizon}m.csv", index=False)
        all_metrics.append(metrics.assign(horizon_m=horizon))
        all_weights.append(weights)

    pd.concat(all_metrics, ignore_index=True).to_csv(
        output_dir / "metrics.csv", index=False
    )
    pd.concat(all_weights, ignore_index=True).to_csv(
        output_dir / "selected_residual_weights.csv", index=False
    )
    print(f"Completed horizons {args.horizons}; metrics in {output_dir.resolve()}, predictions in {predictions.resolve()}")


if __name__ == "__main__":
    main()
