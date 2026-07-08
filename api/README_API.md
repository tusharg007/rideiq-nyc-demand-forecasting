# RideIQ 2.0 FastAPI Service

## What the API Does

This FastAPI service exposes saved RideIQ 2.0 analytics artifacts and selected
forecasting, allocation, and route-intelligence outputs through a lightweight
local API.

It provides:

- service health and project metadata
- executive summary KPIs
- forecasting metrics
- allocation metrics
- top demand zones
- saved best-model forecast samples
- route cluster profiles and top routes
- feature-based prediction using a persisted best-model artifact

## What It Does Not Claim

- it does not claim production dispatch accuracy
- it does not load or score raw TLC parquet files directly
- it does not recompute training, forecasting, or clustering on request
- it does not observe true available driver supply
- it does not provide a raw live predictor from only zone and hour

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn api.main:app --reload
```

Open the interactive docs:

```text
http://127.0.0.1:8000/docs
```

## Available Endpoints

```text
GET  /health
GET  /metadata
GET  /summary/executive
GET  /metrics/forecasting
GET  /metrics/allocation
GET  /demand/top-zones
GET  /forecast/sample
POST /forecast/predict
GET  /allocation/recommendations
GET  /routes/clusters
GET  /routes/top
```

## Example GET Requests

```text
GET /health
GET /metadata
GET /summary/executive
GET /metrics/forecasting?split=test
GET /metrics/allocation?split=test
GET /demand/top-zones?limit=10
GET /forecast/sample?split=test&limit=25
GET /allocation/recommendations?split=test&limit=20
GET /routes/clusters
GET /routes/top?cluster_label=Airport-linked%20high-revenue%20routes&limit=10
```

## Example POST /forecast/predict Request

```json
{
  "hour": 0,
  "day_of_week": 0,
  "is_weekend": 0,
  "month": 3,
  "week_of_year": 12,
  "is_rush_hour": 0,
  "is_night": 1,
  "is_business_hour": 0,
  "hour_sin": 0.0,
  "hour_cos": 1.0,
  "day_of_week_sin": 0.0,
  "day_of_week_cos": 1.0,
  "lag_1h_pickup_count": 0.0,
  "lag_2h_pickup_count": 0.0,
  "lag_3h_pickup_count": 0.0,
  "lag_24h_pickup_count": 0.0,
  "lag_168h_pickup_count": 0.0,
  "rolling_3h_mean": 0.0,
  "rolling_6h_mean": 0.0,
  "rolling_12h_mean": 0.0,
  "rolling_24h_mean": 0.0,
  "rolling_168h_mean": 0.0,
  "rolling_24h_std": 0.0,
  "rolling_168h_std": 0.0,
  "PULocationID": "1",
  "pickup_borough": "EWR",
  "service_zone": "EWR"
}
```

## Important Warnings

`POST /forecast/predict` requires a full lag and rolling feature payload.
Because the selected model depends on those engineered features, this endpoint
is not a raw live predictor from only zone and timestamp.

Fleet allocation outputs are based on saved simulation artifacts. TLC data does
not include actual observed available driver supply, so the allocation layer
uses a simulated 85% supply constraint rather than real operational supply.
