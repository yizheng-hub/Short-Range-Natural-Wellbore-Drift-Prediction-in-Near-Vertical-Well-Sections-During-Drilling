from __future__ import annotations

import numpy as np
import pandas as pd

from natural_drift.coordinate_continuity import audit_coordinate_continuity


def make_trajectory() -> pd.DataFrame:
    md = np.arange(0.0, 61.0)
    return pd.DataFrame(
        {
            "well_id": "ANON-01",
            "MD": md,
            "DEVI": 1.0,
            "XE": 0.01 * md,
            "YN": 0.0,
        }
    )


def test_physically_consistent_window_passes() -> None:
    endpoints = pd.DataFrame({"well_id": ["ANON-01"], "MD": [30.0]})
    audit = audit_coordinate_continuity(endpoints, make_trajectory(), 30.0)
    assert bool(audit.loc[0, "coordinate_window_complete"])
    assert bool(audit.loc[0, "coordinate_window_physically_continuous"])


def test_coordinate_jump_fails() -> None:
    trajectory = make_trajectory()
    trajectory.loc[trajectory["MD"] >= 45.0, "XE"] += 1.0
    endpoints = pd.DataFrame({"well_id": ["ANON-01"], "MD": [30.0]})
    audit = audit_coordinate_continuity(endpoints, trajectory, 30.0)
    assert not bool(audit.loc[0, "coordinate_window_physically_continuous"])
    assert audit.loc[0, "coordinate_window_max_excess_m"] > 0.9
