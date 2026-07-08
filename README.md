# RideIQ 2.0: NYC Taxi Demand Forecasting, Fleet Allocation & Route Intelligence

One-line business summary: an end-to-end data science case study using real NYC
TLC Yellow Taxi data to forecast hourly demand, simulate driver allocation
decisions, and summarize recurring route behavior in a recruiter-friendly
analytics product.

## Dataset Scope

RideIQ 2.0 uses real NYC TLC Yellow Taxi data for:

- January 2024
- February 2024
- March 2024

Reference data:

- `taxi_zone_lookup.csv`

Project scale:

- raw trip volume: about `9.55M` taxi trips
- modeling grain: hourly pickup demand by pickup zone
- feature table size: `578,760` zone-hour rows

## Key Results

- strongest baseline: `same_hour_last_week_baseline`
- baseline test `WAPE`: about `21.3%`
- best ML model: `random_forest_lightweight`
- ML test `WAPE`: about `18.2%`
- relative `WAPE` improvement over the strongest baseline: about `14.6%`
- ML allocation strategy test service rate: about `82.0%`
- last-week allocation baseline test service rate: about `81.0%`
- ML allocation reduced unmet demand by `15,741` pickups on test
- route clustering identified:
  - airport-linked high-revenue routes
  - downtown Manhattan urban connector routes
  - ultra-short high-volume Manhattan local routes

## Business Problem

Taxi demand varies sharply by zone and hour. Fleet operators need better ways
to forecast demand, allocate limited drivers, and understand route behavior so
they can respond to demand concentration and temporal peaks with more structure
than simple historical heuristics.

## Pipeline Architecture

RideIQ 2.0 is organized as a staged workflow:

1. raw data audit
2. operational anomaly analysis
3. business analytics and EDA
4. demand feature engineering
5. forecasting baselines
6. machine learning demand forecasting
7. fleet allocation optimization
8. route intelligence clustering
9. portfolio packaging
10. Streamlit dashboard
11. FastAPI analytics and forecasting service

Code lives under `src/`, delivery layers live under `dashboard/` and `api/`,
and reusable outputs are written to `reports/`.

## Streamlit Dashboard

The project includes a local Streamlit dashboard that presents the case study
as a dark, recruiter-friendly analytics product using saved `reports/` outputs
only.

Install dependencies:

```bash
pip install -r requirements.txt
```

Validate dashboard inputs:

```bash
python dashboard/validate_dashboard_data.py
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

## FastAPI Analytics Service

RideIQ 2.0 also includes a lightweight FastAPI service that exposes saved
project artifacts and selected forecasting, allocation, and route-intelligence
outputs.

Run the API:

```bash
uvicorn api.main:app --reload
```

Interactive docs:

```text
http://127.0.0.1:8000/docs
```

Example API endpoints:

```text
GET /health
GET /metadata
GET /summary/executive
GET /metrics/forecasting?split=test
GET /metrics/allocation?split=test
GET /demand/top-zones?limit=10
GET /forecast/sample?split=test&limit=25
GET /routes/clusters
GET /routes/top?cluster_label=Airport-linked%20high-revenue%20routes&limit=10
POST /forecast/predict
```

Example `POST /forecast/predict` payload:

```json
{
  "hour": 8,
  "day_of_week": 2,
  "is_weekend": 0,
  "month": 3,
  "week_of_year": 11,
  "is_rush_hour": 1,
  "is_night": 0,
  "is_business_hour": 1,
  "hour_sin": 0.866,
  "hour_cos": -0.5,
  "day_of_week_sin": 0.975,
  "day_of_week_cos": -0.223,
  "lag_1h_pickup_count": 22.0,
  "lag_2h_pickup_count": 19.0,
  "lag_3h_pickup_count": 17.0,
  "lag_24h_pickup_count": 25.0,
  "lag_168h_pickup_count": 24.0,
  "rolling_3h_mean": 19.33,
  "rolling_6h_mean": 17.5,
  "rolling_12h_mean": 15.42,
  "rolling_24h_mean": 16.08,
  "rolling_168h_mean": 14.77,
  "rolling_24h_std": 4.11,
  "rolling_168h_std": 5.34,
  "PULocationID": "132",
  "pickup_borough": "Queens",
  "service_zone": "Airports"
}
```

## Folder Structure

```text
rideiq-nyc/
|-- api/
|-- dashboard/
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|-- docs/
|-- models/
|   `-- artifacts/
|-- notebooks/
|-- reports/
|   |-- figures/
|   |-- screenshots/
|   `-- tables/
|-- src/
|   |-- analysis/
|   |-- data/
|   |-- features/
|   |-- models/
|   `-- optimization/
|-- requirements.txt
`-- README.md
```

## Screenshots

### Executive Summary

![Executive Summary](reports/screenshots/dashboard_executive_summary.png)

### Demand Analytics

![Demand Analytics](reports/screenshots/dashboard_demand_analytics.png)

### Forecasting Performance

![Forecasting Performance](reports/screenshots/dashboard_forecasting_performance.png)

### Model Diagnostics

![Model Diagnostics](reports/screenshots/dashboard_model_diagnostics.png)

### Fleet Allocation

![Fleet Allocation](reports/screenshots/dashboard_fleet_allocation.png)

### Route Intelligence

![Route Intelligence](reports/screenshots/dashboard_route_intelligence.png)

### API Documentation

![API Swagger Docs](reports/screenshots/api_swagger_docs.png)

## Limitations

- the project covers only Jan-Mar 2024, not a full seasonal year
- TLC data does not include actual driver supply
- TLC data does not include rider wait time, cancellations, driver IDs,
  platform commission, or surge pricing
- fleet allocation uses a simulated 85% supply constraint rather than observed
  operational supply
- route clusters are descriptive, not causal
- `POST /forecast/predict` requires full lag and rolling features, so it is not
  a raw live predictor from only zone and hour

## Future Work

- extend the time window across more seasons
- add weather and event features
- evaluate richer model tuning and backtesting
- add map-based route and zone exploration
- add real-time inference and monitoring
- deepen the FastAPI layer into a fuller serving product if operational data
  becomes available
