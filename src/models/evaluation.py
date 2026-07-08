"""Evaluation helpers for RideIQ 2.0 demand forecasting baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mean_absolute_error(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def weighted_absolute_percentage_error(y_true: pd.Series, y_pred: pd.Series) -> float:
    denominator = float(np.abs(y_true).sum())
    if denominator == 0:
        return 0.0
    return float(np.abs(y_true - y_pred).sum() / denominator)


def symmetric_mean_absolute_percentage_error(y_true: pd.Series, y_pred: pd.Series) -> float:
    denominator = np.abs(y_true) + np.abs(y_pred)
    numerator = 2.0 * np.abs(y_true - y_pred)
    safe_ratio = np.where(denominator == 0, 0.0, numerator / denominator)
    return float(np.mean(safe_ratio))


def demand_bucket_from_actual(actual: pd.Series) -> pd.Series:
    return pd.cut(
        actual,
        bins=[-0.1, 0.0, 5.0, 25.0, np.inf],
        labels=["zero demand", "low demand", "medium demand", "high demand"],
    ).astype(str)


def build_prediction_frame(
    df: pd.DataFrame,
    model_name: str,
    split_name: str,
    prediction_col: str,
) -> pd.DataFrame:
    output = df.loc[df["split"] == split_name].copy()
    output["model_name"] = model_name
    output["prediction"] = output[prediction_col].clip(lower=0).fillna(0.0)
    output["absolute_error"] = np.abs(output["pickup_count"] - output["prediction"])
    output["squared_error"] = np.square(output["pickup_count"] - output["prediction"])
    output["demand_bucket"] = demand_bucket_from_actual(output["pickup_count"])
    return output


def compute_metrics(prediction_df: pd.DataFrame) -> dict[str, object]:
    y_true = prediction_df["pickup_count"].astype(float)
    y_pred = prediction_df["prediction"].astype(float)
    return {
        "model_name": prediction_df["model_name"].iloc[0],
        "split": prediction_df["split"].iloc[0],
        "row_count": int(len(prediction_df)),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "wape": weighted_absolute_percentage_error(y_true, y_pred),
        "smape": symmetric_mean_absolute_percentage_error(y_true, y_pred),
    }


def summarize_error_by_group(
    prediction_df: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    summary_rows: list[dict[str, object]] = []
    for group_values, group_df in prediction_df.groupby(group_columns, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row = {column: value for column, value in zip(group_columns, group_values)}
        y_true = group_df["pickup_count"].astype(float)
        y_pred = group_df["prediction"].astype(float)
        row.update(
            {
                "row_count": int(len(group_df)),
                "actual_total": float(y_true.sum()),
                "predicted_total": float(y_pred.sum()),
                "mae": mean_absolute_error(y_true, y_pred),
                "rmse": root_mean_squared_error(y_true, y_pred),
                "wape": weighted_absolute_percentage_error(y_true, y_pred),
                "smape": symmetric_mean_absolute_percentage_error(y_true, y_pred),
                "model_name": prediction_df["model_name"].iloc[0],
                "split": prediction_df["split"].iloc[0],
            }
        )
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def select_best_model(metrics_df: pd.DataFrame, split: str, metric: str = "wape") -> pd.Series:
    """Return the best model row for a split using a stable metric ordering."""
    sort_order = [metric]
    for fallback_metric in ["mae", "rmse", "smape", "model_name"]:
        if fallback_metric not in sort_order:
            sort_order.append(fallback_metric)

    return (
        metrics_df[metrics_df["split"] == split]
        .sort_values(sort_order)
        .iloc[0]
    )
