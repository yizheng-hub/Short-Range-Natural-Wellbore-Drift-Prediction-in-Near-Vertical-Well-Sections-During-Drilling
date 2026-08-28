"""Nested complete-well validation for the geometry-anchored residual model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PowerTransformer, StandardScaler

from .constants import PRIMARY_FEATURES
from .geometry import tangent_displacement


@dataclass(frozen=True)
class ModelConfig:
    outer_splits: int = 5
    inner_splits: int = 4
    random_state: int = 42
    n_estimators: int = 600
    learning_rate: float = 0.03
    num_leaves: int = 31


EstimatorFactory = Callable[[ModelConfig], RegressorMixin]


def make_lightgbm(config: ModelConfig) -> RegressorMixin:
    """Create the fixed LightGBM regressor used in the manuscript."""
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required for the manuscript model. Install requirements.txt."
        ) from exc
    return LGBMRegressor(
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=config.random_state,
        n_jobs=-1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def _fit_predict_pair(
    x_train: pd.DataFrame,
    residual_east_train: np.ndarray,
    residual_north_train: np.ndarray,
    x_test: pd.DataFrame,
    config: ModelConfig,
    estimator_factory: EstimatorFactory,
) -> tuple[np.ndarray, np.ndarray]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    transformed_train = pd.DataFrame(
        scaler.fit_transform(imputer.fit_transform(x_train)),
        columns=x_train.columns,
    )
    transformed_test = pd.DataFrame(
        scaler.transform(imputer.transform(x_test)),
        columns=x_train.columns,
    )

    predictions = []
    for target in (residual_east_train, residual_north_train):
        transformer = PowerTransformer(method="yeo-johnson", standardize=True)
        transformed_target = transformer.fit_transform(target.reshape(-1, 1)).ravel()
        model = estimator_factory(config)
        model.fit(transformed_train, transformed_target)
        prediction = np.asarray(model.predict(transformed_test), dtype=float)
        predictions.append(
            transformer.inverse_transform(prediction.reshape(-1, 1)).ravel()
        )
    return predictions[0], predictions[1]


def _validate_input(samples: pd.DataFrame, horizon_m: int, features: tuple[str, ...]) -> None:
    target_columns = {f"delta_XE_{horizon_m}m", f"delta_YN_{horizon_m}m"}
    required = {"well_id", *features, *target_columns}
    missing = required.difference(samples.columns)
    if missing:
        raise ValueError(f"Model table is missing columns: {sorted(missing)}")
    if samples.empty:
        raise ValueError("Model table is empty")
    if samples.duplicated(["well_id", "MD"]).any():
        raise ValueError("Model table contains duplicate well_id/MD rows")
    if samples[list(target_columns)].isna().any().any():
        raise ValueError("Target columns contain missing values")
    well_count = samples["well_id"].nunique()
    if well_count < 2:
        raise ValueError("Complete-well validation requires at least two wells")


def fit_nested_residual_oof(
    samples: pd.DataFrame,
    horizon_m: int,
    config: ModelConfig = ModelConfig(),
    features: tuple[str, ...] = PRIMARY_FEATURES,
    estimator_factory: EstimatorFactory = make_lightgbm,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit strict nested residual models and return OOF rows, weights and metrics."""
    _validate_input(samples, horizon_m, features)
    data = samples.reset_index(drop=True).copy()
    groups = data["well_id"].astype(str).to_numpy()
    well_count = len(np.unique(groups))
    if well_count < config.outer_splits:
        raise ValueError("Fewer wells than requested outer GroupKFold splits")

    target_east = data[f"delta_XE_{horizon_m}m"].to_numpy(float)
    target_north = data[f"delta_YN_{horizon_m}m"].to_numpy(float)
    tangent_east, tangent_north = tangent_displacement(
        data["current_DEVI"].to_numpy(float),
        data["current_AZIM"].to_numpy(float),
        float(horizon_m),
    )
    residual_east = target_east - tangent_east
    residual_north = target_north - tangent_north

    predicted_residual_east = np.full(len(data), np.nan)
    predicted_residual_north = np.full(len(data), np.nan)
    selected_weight = np.full(len(data), np.nan)
    outer_fold = np.full(len(data), -1, dtype=int)
    weight_rows: list[dict[str, float | int]] = []
    alpha_grid = np.linspace(0.0, 1.0, 101)

    outer_cv = GroupKFold(n_splits=config.outer_splits)
    for fold, (outer_train_index, outer_test_index) in enumerate(
        outer_cv.split(data, groups=groups), start=1
    ):
        outer_train_groups = groups[outer_train_index]
        inner_well_count = len(np.unique(outer_train_groups))
        if inner_well_count < config.inner_splits:
            raise ValueError("Fewer outer-training wells than requested inner splits")

        inner_pred_east = np.full(len(outer_train_index), np.nan)
        inner_pred_north = np.full(len(outer_train_index), np.nan)
        inner_cv = GroupKFold(n_splits=config.inner_splits)
        for inner_train_position, inner_test_position in inner_cv.split(
            outer_train_index, groups=outer_train_groups
        ):
            train_index = outer_train_index[inner_train_position]
            test_index = outer_train_index[inner_test_position]
            prediction_east, prediction_north = _fit_predict_pair(
                data.loc[train_index, list(features)],
                residual_east[train_index],
                residual_north[train_index],
                data.loc[test_index, list(features)],
                config,
                estimator_factory,
            )
            inner_pred_east[inner_test_position] = prediction_east
            inner_pred_north[inner_test_position] = prediction_north
        if not np.isfinite(inner_pred_east).all() or not np.isfinite(inner_pred_north).all():
            raise RuntimeError("Inner out-of-fold residual predictions are incomplete")

        inner_scores = np.asarray(
            [
                np.hypot(
                    tangent_east[outer_train_index] + alpha * inner_pred_east
                    - target_east[outer_train_index],
                    tangent_north[outer_train_index] + alpha * inner_pred_north
                    - target_north[outer_train_index],
                ).mean()
                for alpha in alpha_grid
            ]
        )
        best_position = int(np.argmin(inner_scores))
        alpha = float(alpha_grid[best_position])

        outer_prediction_east, outer_prediction_north = _fit_predict_pair(
            data.loc[outer_train_index, list(features)],
            residual_east[outer_train_index],
            residual_north[outer_train_index],
            data.loc[outer_test_index, list(features)],
            config,
            estimator_factory,
        )
        predicted_residual_east[outer_test_index] = outer_prediction_east
        predicted_residual_north[outer_test_index] = outer_prediction_north
        selected_weight[outer_test_index] = alpha
        outer_fold[outer_test_index] = fold
        weight_rows.append(
            {
                "horizon_m": horizon_m,
                "outer_fold": fold,
                "selected_residual_weight": alpha,
                "inner_oof_vector_MAE_m": float(inner_scores[best_position]),
                "inner_train_rows": len(outer_train_index),
                "inner_train_wells": inner_well_count,
            }
        )

    if outer_fold.min() < 1 or not np.isfinite(selected_weight).all():
        raise RuntimeError("Outer out-of-fold prediction is incomplete")
    prediction_east = tangent_east + selected_weight * predicted_residual_east
    prediction_north = tangent_north + selected_weight * predicted_residual_north

    oof = data[["well_id", "MD"]].copy()
    oof["horizon_m"] = horizon_m
    oof["outer_fold"] = outer_fold
    oof["true_delta_XE"] = target_east
    oof["true_delta_YN"] = target_north
    oof["tangent_delta_XE"] = tangent_east
    oof["tangent_delta_YN"] = tangent_north
    oof["predicted_residual_XE"] = predicted_residual_east
    oof["predicted_residual_YN"] = predicted_residual_north
    oof["selected_residual_weight"] = selected_weight
    oof["predicted_delta_XE"] = prediction_east
    oof["predicted_delta_YN"] = prediction_north
    metrics = summarize_predictions(oof)
    return oof, pd.DataFrame(weight_rows), metrics


def _direction_error_deg(
    true_east: np.ndarray,
    true_north: np.ndarray,
    predicted_east: np.ndarray,
    predicted_north: np.ndarray,
) -> np.ndarray:
    true_magnitude = np.hypot(true_east, true_north)
    predicted_magnitude = np.hypot(predicted_east, predicted_north)
    valid = (true_magnitude > 1e-9) & (predicted_magnitude > 1e-9)
    error = np.full(len(true_east), np.nan)
    cosine = (
        true_east[valid] * predicted_east[valid]
        + true_north[valid] * predicted_north[valid]
    ) / (true_magnitude[valid] * predicted_magnitude[valid])
    error[valid] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return error


def summarize_predictions(oof: pd.DataFrame) -> pd.DataFrame:
    """Calculate the frozen pooled metrics for one OOF prediction table."""
    true_east = oof["true_delta_XE"].to_numpy(float)
    true_north = oof["true_delta_YN"].to_numpy(float)
    predicted_east = oof["predicted_delta_XE"].to_numpy(float)
    predicted_north = oof["predicted_delta_YN"].to_numpy(float)
    vector_error = np.hypot(predicted_east - true_east, predicted_north - true_north)
    magnitude_error = np.abs(
        np.hypot(predicted_east, predicted_north) - np.hypot(true_east, true_north)
    )
    direction_error = _direction_error_deg(
        true_east, true_north, predicted_east, predicted_north
    )
    values = {
        "endpoints": len(oof),
        "wells": oof["well_id"].nunique(),
        "east_R2": r2_score(true_east, predicted_east),
        "north_R2": r2_score(true_north, predicted_north),
        "east_MAE_m": mean_absolute_error(true_east, predicted_east),
        "north_MAE_m": mean_absolute_error(true_north, predicted_north),
        "east_RMSE_m": mean_squared_error(true_east, predicted_east) ** 0.5,
        "north_RMSE_m": mean_squared_error(true_north, predicted_north) ** 0.5,
        "displacement_vector_MAE_m": vector_error.mean(),
        "displacement_vector_RMSE_m": np.sqrt(np.mean(np.square(vector_error))),
        "displacement_magnitude_MAE_m": magnitude_error.mean(),
        "direction_MAE_deg": np.nanmean(direction_error),
        "direction_within_30deg": np.nanmean(direction_error <= 30.0),
        "direction_within_45deg": np.nanmean(direction_error <= 45.0),
        "east_sign_agreement": np.mean(np.sign(true_east) == np.sign(predicted_east)),
        "north_sign_agreement": np.mean(np.sign(true_north) == np.sign(predicted_north)),
    }
    return pd.DataFrame([values])
