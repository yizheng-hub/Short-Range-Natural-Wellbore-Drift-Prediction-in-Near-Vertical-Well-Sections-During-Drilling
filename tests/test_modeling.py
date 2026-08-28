from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from natural_drift.constants import PRIMARY_FEATURES
from natural_drift.geometry import tangent_displacement
from natural_drift.modeling import ModelConfig, fit_nested_residual_oof


def make_samples() -> pd.DataFrame:
    rows = []
    for well_number in range(6):
        for station in range(12):
            md = 1000.0 + 20.0 * well_number + station
            inclination = 0.4 + 0.03 * well_number + 0.01 * station
            azimuth = (25.0 * well_number + 2.0 * station) % 360.0
            row = {
                "well_id": f"ANON-{well_number:02d}",
                "MD": md,
                "current_TVD": md - 0.1,
                "current_DEVI": inclination,
                "current_AZIM": azimuth,
                "current_XE": 0.02 * station,
                "current_YN": -0.01 * station,
                "current_closure_distance": 0.03 * station,
            }
            for window in (10, 30):
                row.update(
                    {
                        f"DEVI_slope_{window}m": 0.01 + well_number * 0.001,
                        f"DEVI_delta_{window}m": inclination * window / 100.0,
                        f"AZIM_slope_{window}m": 0.2 + station * 0.001,
                        f"AZIM_delta_{window}m": 2.0 + well_number * 0.1,
                        f"closure_slope_{window}m": 0.003,
                        f"closure_delta_{window}m": 0.03,
                        f"XE_slope_{window}m": 0.02,
                        f"YN_slope_{window}m": -0.01,
                    }
                )
            tangent_east, tangent_north = tangent_displacement(
                np.array([inclination]), np.array([azimuth]), 30.0
            )
            row["delta_XE_30m"] = tangent_east[0] + 0.002 * station + 0.001 * well_number
            row["delta_YN_30m"] = tangent_north[0] - 0.0015 * station + 0.0005 * well_number
            rows.append(row)
    frame = pd.DataFrame(rows)
    assert frame[list(PRIMARY_FEATURES)].notna().all().all()
    return frame


def test_nested_protocol_produces_complete_whole_well_oof_predictions() -> None:
    config = ModelConfig(outer_splits=3, inner_splits=2)
    oof, weights, metrics = fit_nested_residual_oof(
        make_samples(),
        horizon_m=30,
        config=config,
        estimator_factory=lambda _: LinearRegression(),
    )
    assert len(oof) == 72
    assert len(weights) == 3
    assert oof[["predicted_delta_XE", "predicted_delta_YN"]].notna().all().all()
    assert weights["selected_residual_weight"].between(0.0, 1.0).all()
    assert oof.groupby("well_id")["outer_fold"].nunique().eq(1).all()
    assert metrics.loc[0, "displacement_vector_MAE_m"] >= 0.0


def test_lightgbm_protocol_smoke() -> None:
    pytest.importorskip("lightgbm")
    config = ModelConfig(
        outer_splits=3,
        inner_splits=2,
        n_estimators=5,
        learning_rate=0.05,
        num_leaves=7,
    )
    oof, weights, _ = fit_nested_residual_oof(
        make_samples(), horizon_m=30, config=config
    )
    assert len(oof) == 72
    assert len(weights) == 3
