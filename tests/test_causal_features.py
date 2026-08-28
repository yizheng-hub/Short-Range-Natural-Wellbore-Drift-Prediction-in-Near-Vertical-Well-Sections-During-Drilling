from __future__ import annotations

import numpy as np
import pandas as pd

from natural_drift.causal_features import (
    STATE_FIELDS,
    build_causal_state_grid,
    build_history_features,
)
from natural_drift.constants import PRIMARY_FEATURES


def make_causal_grid() -> pd.DataFrame:
    md = np.arange(0.0, 41.0)
    frame = pd.DataFrame(
        {
            "well_id": "ANON-01",
            "natural_segment_id": "RUN-1",
            "MD": md,
            "current_TVD": md,
            "current_DEVI": 0.1 * md,
            "current_AZIM": (350.0 + md) % 360.0,
            "current_XE": 0.02 * md,
            "current_YN": -0.01 * md,
            "current_closure_distance": np.hypot(0.02 * md, -0.01 * md),
        }
    )
    for field in STATE_FIELDS:
        frame[f"current_{field}_source_md"] = md
    return frame


def test_builds_all_23_features_with_stepwise_causality() -> None:
    result = build_history_features(make_causal_grid())
    row = result.loc[result["MD"] == 30.0].iloc[0]
    assert bool(row["prediction_time_causal_valid"])
    assert pd.notna(row[list(PRIMARY_FEATURES)]).all()
    assert np.isclose(row["DEVI_delta_10m"], 1.0)
    assert np.isclose(row["AZIM_delta_30m"], 30.0)


def test_rejects_a_history_state_sourced_below_its_step() -> None:
    grid = make_causal_grid()
    grid.loc[grid["MD"] == 20.0, "current_DEVI_source_md"] = 21.0
    result = build_history_features(grid)
    row = result.loc[result["MD"] == 30.0].iloc[0]
    assert not bool(row["prediction_history_10m_causal_complete"])
    assert not bool(row["prediction_time_causal_valid"])


def test_backward_state_reconstruction_never_uses_future_source_rows() -> None:
    prediction_grid = pd.DataFrame(
        {
            "well_id": ["ANON-01"] * 3,
            "natural_segment_id": ["RUN-1"] * 3,
            "MD": [10.0, 11.0, 12.0],
        }
    )
    source_rows = pd.DataFrame(
        {
            "well_id": ["ANON-01", "ANON-01"],
            "MD": [10.0, 12.0],
            "TVD": [9.9, 11.9],
            "DEVI": [1.0, 2.0],
            "AZIM": [350.0, 5.0],
            "XE": [0.1, 0.2],
            "YN": [0.0, 0.1],
            "closure_distance": [np.nan, np.nan],
        }
    )
    states = build_causal_state_grid(prediction_grid, source_rows)
    middle = states.loc[states["MD"] == 11.0].iloc[0]
    assert middle["current_DEVI"] == 1.0
    assert middle["current_DEVI_source_md"] == 10.0
    assert middle["current_closure_distance_source_md"] == 10.0
