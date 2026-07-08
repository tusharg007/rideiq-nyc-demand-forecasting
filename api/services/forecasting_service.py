from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import HTTPException

from api.schemas import ForecastFeaturePayload
from api.services.artifact_loader import load_best_model, load_csv, load_model_metadata


def get_forecasting_metrics(split: str | None = None) -> dict:
    baseline_df = load_csv("forecasting_baseline_metrics.csv")
    ml_df = load_csv("ml_model_metrics.csv")
    comparison_df = load_csv("ml_vs_baseline_comparison.csv")

    if split is not None:
        baseline_df = baseline_df[baseline_df["split"] == split]
        ml_df = ml_df[ml_df["split"] == split]
        comparison_df = comparison_df[comparison_df["split"] == split]

    return {
        "baseline_metrics": baseline_df.to_dict(orient="records"),
        "ml_model_metrics": ml_df.to_dict(orient="records"),
        "ml_vs_baseline_comparison": comparison_df.to_dict(orient="records"),
    }


def get_forecast_samples(split: str, zone_id: int | None = None, limit: int = 100) -> list[dict]:
    filename = f"ml_best_model_predictions_{split}.csv"
    df = load_csv(filename)
    if zone_id is not None and "PULocationID" in df.columns:
        df = df[pd.to_numeric(df["PULocationID"], errors="coerce") == zone_id]
    columns = [
        "datetime_hour",
        "PULocationID",
        "pickup_zone",
        "pickup_borough",
        "pickup_count",
        "prediction",
        "absolute_error",
        "demand_bucket",
    ]
    available_columns = [column for column in columns if column in df.columns]
    return df[available_columns].head(limit).to_dict(orient="records")


def predict_from_features(payload: ForecastFeaturePayload) -> dict:
    metadata = load_model_metadata()
    model = load_best_model()
    feature_order = metadata["leakage_safe_features"]

    payload_dict = payload.model_dump()
    missing_features = [feature for feature in feature_order if feature not in payload_dict]
    if missing_features:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required features for prediction: {missing_features}",
        )

    input_df = pd.DataFrame([payload_dict], columns=feature_order)
    for numeric_col in metadata["numeric_features"]:
        input_df[numeric_col] = pd.to_numeric(input_df[numeric_col], errors="coerce").fillna(0.0)
    input_df["PULocationID"] = input_df["PULocationID"].astype(str)
    input_df["pickup_borough"] = input_df["pickup_borough"].astype(str)
    input_df["service_zone"] = input_df["service_zone"].astype(str)

    predicted_value = float(np.clip(model.predict(input_df)[0], a_min=0.0, a_max=None))
    return {
        "predicted_pickups": predicted_value,
        "model_name": metadata["model_name"],
        "warning": metadata["warning"],
    }
