"""Directional-survey geometry used by the forecasting protocol."""

from __future__ import annotations

import numpy as np


def tangent_displacement(
    inclination_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    horizon_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return eastward and northward tangent displacement."""
    inclination = np.deg2rad(np.asarray(inclination_deg, dtype=float))
    azimuth = np.deg2rad(np.asarray(azimuth_deg, dtype=float))
    east = float(horizon_m) * np.sin(inclination) * np.sin(azimuth)
    north = float(horizon_m) * np.sin(inclination) * np.cos(azimuth)
    return east, north


def minimum_curvature_displacement(
    current_inclination_deg: np.ndarray,
    current_azimuth_deg: np.ndarray,
    inclination_change_deg: np.ndarray,
    azimuth_change_deg: np.ndarray,
    course_length_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct one-course horizontal displacement by minimum curvature."""
    inc1 = np.deg2rad(np.asarray(current_inclination_deg, dtype=float))
    azi1 = np.deg2rad(np.asarray(current_azimuth_deg, dtype=float))
    inc2 = np.deg2rad(
        np.asarray(current_inclination_deg, dtype=float)
        + np.asarray(inclination_change_deg, dtype=float)
    )
    azi2 = np.deg2rad(
        (
            np.asarray(current_azimuth_deg, dtype=float)
            + np.asarray(azimuth_change_deg, dtype=float)
        )
        % 360.0
    )
    dogleg = np.arccos(
        np.clip(
            np.cos(inc1) * np.cos(inc2)
            + np.sin(inc1) * np.sin(inc2) * np.cos(azi2 - azi1),
            -1.0,
            1.0,
        )
    )
    ratio = np.ones_like(dogleg)
    curved = dogleg > 1e-8
    ratio[curved] = 2.0 * np.tan(dogleg[curved] / 2.0) / dogleg[curved]
    east = float(course_length_m) / 2.0 * (
        np.sin(inc1) * np.sin(azi1) + np.sin(inc2) * np.sin(azi2)
    ) * ratio
    north = float(course_length_m) / 2.0 * (
        np.sin(inc1) * np.cos(azi1) + np.sin(inc2) * np.cos(azi2)
    ) * ratio
    return east, north
