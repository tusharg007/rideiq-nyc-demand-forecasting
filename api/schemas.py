from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    project: str
    service: str


class MetadataResponse(BaseModel):
    project_name: str
    dataset_scope: str
    raw_trip_count: int | None
    feature_table_rows: int | None
    best_baseline: str | None
    best_ml_model: str | None
    route_cluster_labels: list[str]
    limitations_summary: list[str]


class ExecutiveSummaryResponse(BaseModel):
    raw_trip_count: int | None
    feature_table_rows: int | None
    baseline_test_wape: float | None
    ml_test_wape: float | None
    relative_wape_improvement_pct: float | None
    ml_allocation_service_rate: float | None
    last_week_allocation_service_rate: float | None
    unmet_demand_reduction: int | None
    route_cluster_labels: list[str]


class ForecastFeaturePayload(BaseModel):
    hour: float
    day_of_week: float
    is_weekend: float
    month: float
    week_of_year: float
    is_rush_hour: float
    is_night: float
    is_business_hour: float
    hour_sin: float
    hour_cos: float
    day_of_week_sin: float
    day_of_week_cos: float
    lag_1h_pickup_count: float
    lag_2h_pickup_count: float
    lag_3h_pickup_count: float
    lag_24h_pickup_count: float
    lag_168h_pickup_count: float
    rolling_3h_mean: float
    rolling_6h_mean: float
    rolling_12h_mean: float
    rolling_24h_mean: float
    rolling_168h_mean: float
    rolling_24h_std: float
    rolling_168h_std: float
    PULocationID: str | int
    pickup_borough: str
    service_zone: str


class ForecastPredictionResponse(BaseModel):
    predicted_pickups: float
    model_name: str
    warning: str


SplitLiteral = Literal["validation", "test"]
