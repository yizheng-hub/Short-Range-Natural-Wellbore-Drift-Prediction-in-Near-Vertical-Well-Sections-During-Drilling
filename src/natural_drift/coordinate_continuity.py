"""Generic physical-continuity audit for trajectory-coordinate windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_TRAJECTORY_COLUMNS = {"well_id", "MD", "DEVI", "XE", "YN"}


def audit_coordinate_continuity(
    endpoints: pd.DataFrame,
    trajectory: pd.DataFrame,
    horizon_m: float,
    history_m: float = 30.0,
    coordinate_tolerance_m: float = 0.05,
    grid_step_m: float = 1.0,
) -> pd.DataFrame:
    """Audit every adjacent step from ``MD-history`` through ``MD+horizon``.

    A step passes when horizontal displacement is no greater than its measured-
    depth increment times the sine of the larger adjacent inclination, plus the
    coordinate-precision tolerance.
    """
    missing = REQUIRED_TRAJECTORY_COLUMNS.difference(trajectory.columns)
    if missing:
        raise ValueError(f"Trajectory is missing columns: {sorted(missing)}")
    endpoint_missing = {"well_id", "MD"}.difference(endpoints.columns)
    if endpoint_missing:
        raise ValueError(f"Endpoints are missing columns: {sorted(endpoint_missing)}")
    if trajectory.duplicated(["well_id", "MD"]).any():
        raise ValueError("Trajectory contains duplicate well_id/MD rows")
    if grid_step_m <= 0 or history_m < 0 or horizon_m <= 0:
        raise ValueError("Grid step and horizon must be positive; history cannot be negative")

    expected_points = int(round((history_m + horizon_m) / grid_step_m)) + 1
    grid_tolerance = max(1e-6, grid_step_m * 0.01)
    result = pd.DataFrame(index=endpoints.index)
    result["coordinate_window_point_count"] = 0
    result["coordinate_window_complete"] = False
    result["coordinate_window_all_available"] = False
    result["coordinate_window_max_step_displacement_m"] = np.nan
    result["coordinate_window_max_step_limit_m"] = np.nan
    result["coordinate_window_max_excess_m"] = np.nan
    result["coordinate_window_physically_continuous"] = False

    groups = {
        str(well): group.sort_values("MD")
        for well, group in trajectory.groupby(trajectory["well_id"].astype(str), sort=False)
    }
    endpoint_groups = endpoints.groupby(endpoints["well_id"].astype(str), sort=False)
    for well, endpoint_group in endpoint_groups:
        well_trajectory = groups.get(str(well))
        if well_trajectory is None:
            continue
        md = pd.to_numeric(well_trajectory["MD"], errors="coerce").to_numpy(float)
        devi = pd.to_numeric(well_trajectory["DEVI"], errors="coerce").to_numpy(float)
        xe = pd.to_numeric(well_trajectory["XE"], errors="coerce").to_numpy(float)
        yn = pd.to_numeric(well_trajectory["YN"], errors="coerce").to_numpy(float)

        for row_index, prediction_md in zip(
            endpoint_group.index,
            pd.to_numeric(endpoint_group["MD"], errors="coerce").to_numpy(float),
        ):
            start_md = prediction_md - history_m
            end_md = prediction_md + horizon_m
            left = int(np.searchsorted(md, start_md - grid_tolerance, side="left"))
            right = int(np.searchsorted(md, end_md + grid_tolerance, side="right"))
            window_md = md[left:right]
            window_devi = devi[left:right]
            window_xe = xe[left:right]
            window_yn = yn[left:right]
            result.at[row_index, "coordinate_window_point_count"] = len(window_md)
            complete = bool(
                len(window_md) == expected_points
                and abs(window_md[0] - start_md) <= grid_tolerance
                and abs(window_md[-1] - end_md) <= grid_tolerance
                and np.all(np.abs(np.diff(window_md) - grid_step_m) <= grid_tolerance)
            )
            result.at[row_index, "coordinate_window_complete"] = complete
            available = bool(
                complete
                and np.isfinite(window_devi).all()
                and np.isfinite(window_xe).all()
                and np.isfinite(window_yn).all()
            )
            result.at[row_index, "coordinate_window_all_available"] = available
            if not available:
                continue

            step_md = np.abs(np.diff(window_md))
            step_displacement = np.hypot(np.diff(window_xe), np.diff(window_yn))
            step_inclination = np.maximum(
                np.abs(window_devi[:-1]), np.abs(window_devi[1:])
            )
            step_limit = (
                step_md * np.sin(np.deg2rad(step_inclination))
                + coordinate_tolerance_m
            )
            step_excess = step_displacement - step_limit
            result.at[row_index, "coordinate_window_max_step_displacement_m"] = float(
                np.max(step_displacement)
            )
            result.at[row_index, "coordinate_window_max_step_limit_m"] = float(
                np.max(step_limit)
            )
            result.at[row_index, "coordinate_window_max_excess_m"] = float(
                np.max(step_excess)
            )
            result.at[row_index, "coordinate_window_physically_continuous"] = bool(
                np.max(step_excess) <= 1e-9
            )
    return result
