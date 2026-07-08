from __future__ import annotations

import pandas as pd

from api.services.artifact_loader import load_csv


def get_allocation_metrics(split: str | None = None) -> dict:
    df = load_csv("fleet_allocation_metrics.csv")
    if split is not None:
        df = df[df["split"] == split]
    return {"allocation_metrics": df.to_dict(orient="records")}


def get_allocation_recommendations(
    split: str,
    hour: int | None = None,
    limit: int = 20,
) -> list[dict]:
    df = load_csv("fleet_allocation_zone_recommendations_sample.csv")
    if "split" in df.columns:
        df = df[df["split"] == split]
    if hour is not None and "datetime_hour" in df.columns:
        timestamps = pd.to_datetime(df["datetime_hour"], errors="coerce")
        df = df.loc[timestamps.dt.hour == hour].copy()

    preferred_columns = [
        "datetime_hour",
        "pickup_zone",
        "pickup_borough",
        "pickup_count",
        "prediction",
        "ml_forecast_allocation_allocated_drivers",
        "ml_forecast_allocation_unmet_demand",
        "ml_forecast_allocation_idle_drivers",
        "strategy",
    ]
    available_columns = [column for column in preferred_columns if column in df.columns]
    if not available_columns:
        available_columns = df.columns.tolist()
    return df[available_columns].head(limit).to_dict(orient="records")
