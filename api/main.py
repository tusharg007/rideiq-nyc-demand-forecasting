from __future__ import annotations

from fastapi import FastAPI, Query

from api.schemas import (
    ExecutiveSummaryResponse,
    ForecastFeaturePayload,
    ForecastPredictionResponse,
    HealthResponse,
    MetadataResponse,
    SplitLiteral,
)
from api.services.allocation_service import (
    get_allocation_metrics,
    get_allocation_recommendations,
)
from api.services.forecasting_service import (
    get_forecast_samples,
    get_forecasting_metrics,
    predict_from_features,
)
from api.services.route_service import get_route_clusters, get_top_routes
from api.services.summary_service import get_executive_summary, get_metadata
from api.services.artifact_loader import load_csv


app = FastAPI(
    title="RideIQ 2.0 FastAPI Analytics Service",
    description="Local analytics and forecasting service over saved RideIQ project artifacts.",
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        project="RideIQ 2.0",
        service="FastAPI analytics service",
    )


@app.get("/metadata", response_model=MetadataResponse)
def metadata() -> MetadataResponse:
    return MetadataResponse(**get_metadata())


@app.get("/summary/executive", response_model=ExecutiveSummaryResponse)
def executive_summary() -> ExecutiveSummaryResponse:
    return ExecutiveSummaryResponse(**get_executive_summary())


@app.get("/metrics/forecasting")
def forecasting_metrics(split: SplitLiteral | None = None):
    return get_forecasting_metrics(split=split)


@app.get("/metrics/allocation")
def allocation_metrics(split: SplitLiteral | None = None):
    return get_allocation_metrics(split=split)


@app.get("/demand/top-zones")
def top_demand_zones(limit: int = Query(default=10, ge=1, le=100)):
    df = load_csv("demand_by_zone.csv")
    return {"top_zones": df.head(limit).to_dict(orient="records")}


@app.get("/forecast/sample")
def forecast_sample(
    split: SplitLiteral = Query(...),
    zone_id: int | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
):
    return {
        "split": split,
        "samples": get_forecast_samples(split=split, zone_id=zone_id, limit=limit),
    }


@app.post("/forecast/predict", response_model=ForecastPredictionResponse)
def forecast_predict(payload: ForecastFeaturePayload) -> ForecastPredictionResponse:
    return ForecastPredictionResponse(**predict_from_features(payload))


@app.get("/allocation/recommendations")
def allocation_recommendations(
    split: SplitLiteral = Query(...),
    hour: int | None = Query(default=None, ge=0, le=23),
    limit: int = Query(default=20, ge=1, le=100),
):
    return {
        "split": split,
        "recommendations": get_allocation_recommendations(split=split, hour=hour, limit=limit),
    }


@app.get("/routes/clusters")
def route_clusters():
    return {"route_clusters": get_route_clusters()}


@app.get("/routes/top")
def route_top(
    cluster_label: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
):
    return {"top_routes": get_top_routes(cluster_label=cluster_label, limit=limit)}
