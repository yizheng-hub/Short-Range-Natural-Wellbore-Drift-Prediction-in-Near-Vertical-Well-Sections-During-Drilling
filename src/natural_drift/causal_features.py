"""Construct the frozen trajectory-history features from a causal 1 m state grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import PRIMARY_FEATURES


WINDOWS_M = (10, 30)
STATE_FIELDS = ("TVD", "DEVI", "AZIM", "XE", "YN", "closure_distance")


def build_causal_state_grid(
    prediction_grid: pd.DataFrame,
    source_rows: pd.DataFrame,
    max_source_age_m: float = 100.0,
) -> pd.DataFrame:
    """Backward as-of reconstruction of current states on a prediction grid.

    ``prediction_grid`` supplies anonymous ``well_id``, ``MD`` and any grouping
    columns to retain. ``source_rows`` supplies ``well_id``, source-row ``MD``
    and the six state fields. A value is never taken from below the grid depth.
    """
    grid_required = {"well_id", "MD"}
    source_required = {"well_id", "MD", *STATE_FIELDS}
    if missing := grid_required.difference(prediction_grid.columns):
        raise ValueError(f"Prediction grid is missing columns: {sorted(missing)}")
    if missing := source_required.difference(source_rows.columns):
        raise ValueError(f"Source rows are missing columns: {sorted(missing)}")
    if prediction_grid.duplicated(["well_id", "MD"]).any():
        raise ValueError("Prediction grid contains duplicate well_id/MD rows")
    if source_rows.duplicated(["well_id", "MD"]).any():
        raise ValueError("Source rows contain duplicate well_id/MD rows")
    if max_source_age_m <= 0:
        raise ValueError("max_source_age_m must be positive")

    result = prediction_grid.copy()
    for field in STATE_FIELDS:
        result[f"current_{field}"] = np.nan
        result[f"current_{field}_source_md"] = np.nan

    source_groups = {
        str(well): group.sort_values("MD")
        for well, group in source_rows.groupby(source_rows["well_id"].astype(str), sort=False)
    }
    for well, grid_group in prediction_grid.groupby(
        prediction_grid["well_id"].astype(str), sort=False
    ):
        source_group = source_groups.get(str(well))
        if source_group is None:
            continue
        target_md = pd.to_numeric(grid_group["MD"], errors="coerce").to_numpy(float)
        for field in STATE_FIELDS:
            numeric = source_group[["MD", field]].apply(pd.to_numeric, errors="coerce")
            numeric = numeric.dropna().sort_values("MD")
            source_md = numeric["MD"].to_numpy(float)
            source_value = numeric[field].to_numpy(float)
            if len(source_md) == 0:
                continue
            positions = np.searchsorted(source_md, target_md, side="right") - 1
            valid_position = positions >= 0
            clipped = np.clip(positions, 0, len(source_md) - 1)
            selected_md = source_md[clipped]
            valid = (
                valid_position
                & np.isfinite(target_md)
                & (selected_md <= target_md + 1e-6)
                & (target_md - selected_md <= max_source_age_m + 1e-6)
            )
            row_indices = grid_group.index.to_numpy()
            result.loc[row_indices[valid], f"current_{field}"] = source_value[clipped[valid]]
            result.loc[
                row_indices[valid], f"current_{field}_source_md"
            ] = selected_md[valid]

    closure_missing = result["current_closure_distance"].isna()
    coordinate_available = result[["current_XE", "current_YN"]].notna().all(axis=1)
    fallback = closure_missing & coordinate_available
    result.loc[fallback, "current_closure_distance"] = np.hypot(
        result.loc[fallback, "current_XE"].to_numpy(float),
        result.loc[fallback, "current_YN"].to_numpy(float),
    )
    result.loc[fallback, "current_closure_distance_source_md"] = np.maximum(
        result.loc[fallback, "current_XE_source_md"].to_numpy(float),
        result.loc[fallback, "current_YN_source_md"].to_numpy(float),
    )
    return result


def _slope(depth: np.ndarray, values: np.ndarray) -> float:
    if len(values) < 2 or not np.isfinite(values).all():
        return np.nan
    centered_depth = depth - depth.mean()
    denominator = float(np.square(centered_depth).sum())
    if denominator <= 0:
        return np.nan
    return float(np.sum(centered_depth * (values - values.mean())) / denominator)


def _wrap_degrees(value: float) -> float:
    return float((value + 180.0) % 360.0 - 180.0)


def _unwrap_degrees_with_missing(values: np.ndarray) -> np.ndarray:
    result = np.full(len(values), np.nan)
    finite = np.isfinite(values)
    starts = np.where(finite & ~np.r_[False, finite[:-1]])[0]
    ends = np.where(finite & ~np.r_[finite[1:], False])[0] + 1
    for start, end in zip(starts, ends):
        result[start:end] = np.rad2deg(np.unwrap(np.deg2rad(values[start:end])))
    return result


def build_history_features(
    causal_grid: pd.DataFrame,
    segment_column: str = "natural_segment_id",
    grid_step_m: float = 1.0,
) -> pd.DataFrame:
    """Build 10/30 m histories while enforcing source_md <= each history step MD.

    The input must already contain backward as-of current states. Each state field
    requires a matching ``current_<field>_source_md`` provenance column. Windows
    cannot cross a well or natural-operation segment boundary.
    """
    required = {"well_id", segment_column, "MD"}
    for field in STATE_FIELDS:
        required.add(f"current_{field}")
        required.add(f"current_{field}_source_md")
    missing = required.difference(causal_grid.columns)
    if missing:
        raise ValueError(f"Causal grid is missing columns: {sorted(missing)}")
    if causal_grid.duplicated(["well_id", "MD"]).any():
        raise ValueError("Causal grid contains duplicate well_id/MD rows")
    if grid_step_m <= 0:
        raise ValueError("grid_step_m must be positive")

    result = causal_grid.copy()
    for feature in PRIMARY_FEATURES:
        if feature != "MD" and feature not in result:
            result[feature] = np.nan
    result["prediction_current_causal_complete"] = False
    result["prediction_history_10m_causal_complete"] = False
    result["prediction_history_30m_causal_complete"] = False
    result["prediction_time_causal_valid"] = False

    state_columns = [f"current_{field}" for field in STATE_FIELDS]
    source_columns = [f"current_{field}_source_md" for field in STATE_FIELDS]
    grid_tolerance = max(1e-6, grid_step_m * 0.01)

    for _, group in result.groupby(["well_id", segment_column], sort=False):
        ordered = group.sort_values("MD")
        indices = ordered.index.to_numpy()
        md = pd.to_numeric(ordered["MD"], errors="coerce").to_numpy(float)
        states = ordered[state_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        sources = ordered[source_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        current_valid = (
            np.isfinite(md)
            & np.isfinite(states).all(axis=1)
            & np.isfinite(sources).all(axis=1)
            & np.all(sources <= md[:, None] + 1e-6, axis=1)
        )
        result.loc[indices, "prediction_current_causal_complete"] = current_valid

        azimuth_unwrapped = _unwrap_degrees_with_missing(
            states[:, STATE_FIELDS.index("AZIM")]
        )
        source_values = {
            "DEVI": states[:, STATE_FIELDS.index("DEVI")],
            "AZIM": azimuth_unwrapped,
            "closure": states[:, STATE_FIELDS.index("closure_distance")],
            "XE": states[:, STATE_FIELDS.index("XE")],
            "YN": states[:, STATE_FIELDS.index("YN")],
        }

        for position, row_index in enumerate(indices):
            for window in WINDOWS_M:
                start_md = md[position] - window
                start = int(np.searchsorted(md, start_md - grid_tolerance, side="left"))
                window_md = md[start : position + 1]
                expected_points = int(round(window / grid_step_m)) + 1
                complete_depth = bool(
                    len(window_md) == expected_points
                    and abs(window_md[0] - start_md) <= grid_tolerance
                    and np.all(np.abs(np.diff(window_md) - grid_step_m) <= grid_tolerance)
                )
                stepwise_causal = bool(
                    complete_depth
                    and current_valid[start : position + 1].all()
                    and np.all(
                        sources[start : position + 1]
                        <= window_md[:, None] + 1e-6
                    )
                )
                result.at[
                    row_index, f"prediction_history_{window}m_causal_complete"
                ] = stepwise_causal
                if not stepwise_causal:
                    continue

                for name in ("DEVI", "AZIM", "closure"):
                    values = source_values[name][start : position + 1]
                    result.at[row_index, f"{name}_slope_{window}m"] = _slope(
                        window_md, values
                    )
                    delta = float(values[-1] - values[0])
                    result.at[row_index, f"{name}_delta_{window}m"] = (
                        _wrap_degrees(delta) if name == "AZIM" else delta
                    )
                for name in ("XE", "YN"):
                    values = source_values[name][start : position + 1]
                    result.at[row_index, f"{name}_slope_{window}m"] = _slope(
                        window_md, values
                    )

    result["prediction_time_causal_valid"] = (
        result["prediction_current_causal_complete"].astype(bool)
        & result["prediction_history_10m_causal_complete"].astype(bool)
        & result["prediction_history_30m_causal_complete"].astype(bool)
        & result[list(PRIMARY_FEATURES)].notna().all(axis=1)
    )
    return result
