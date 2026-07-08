# RideIQ 2.0 — NYC Taxi Demand Forecasting, Fleet Allocation & Route Intelligence

An end-to-end data science platform that analyzes 9.55M NYC taxi trips, forecasts hourly zone-level demand, simulates fleet allocation under constrained driver supply, and clusters route patterns for business intelligence.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Service-009688?style=flat-square&logo=fastapi&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Forecasting-4F46E5?style=flat-square)
![Geospatial Analytics](https://img.shields.io/badge/Geospatial-Analytics-0F766E?style=flat-square)

---

## Problem Statement

NYC taxi demand is uneven across boroughs, zones, hours, weekdays, weekends, and airport-linked corridors. That creates a practical operations problem: drivers are limited, demand shifts quickly, and simple historical averages often miss where supply needs to move next.

RideIQ 2.0 approaches that problem as a full data science workflow rather than a single model notebook. It combines demand forecasting, decision-layer allocation simulation, and route clustering so the work is useful not only for prediction, but also for business interpretation.

## Business Value

- Forecast hourly taxi pickup demand at the taxi-zone level.
- Simulate how limited driver supply could be allocated under forecast uncertainty.
- Compare ML performance against strong temporal baselines before claiming improvement.
- Add route-level business intelligence through interpretable route clustering.
- Package the work into a dashboard, API, and interview-ready case study.

## Key Results

| Metric | Result |
|---|---:|
| Raw dataset | 9,554,778 NYC Yellow Taxi trips |
| Forecasting table | 578,760 zone-hour rows |
| Best baseline | `same_hour_last_week_baseline` |
| Baseline test WAPE | 21.3% |
| Best ML model | `random_forest_lightweight` |
| ML test WAPE | 18.2% |
| Relative WAPE improvement | 14.6% |
| ML allocation service rate | 82.0% |
| Last-week allocation service rate | 81.0% |
| Unmet demand reduction | 15,741 pickups |
| Route clusters | Airport-linked high-revenue routes; Downtown Manhattan urban connector routes; Ultra-short high-volume Manhattan local routes |

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Data Science Workflow](#data-science-workflow)
- [Data Quality and Cleaning](#data-quality-and-cleaning)
- [Feature Engineering](#feature-engineering)
- [Modeling Approach](#modeling-approach)
- [Results](#results)
- [Model Diagnostics](#model-diagnostics)
- [Dashboard](#dashboard)
- [FastAPI Service](#fastapi-service)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Interview Talking Points](#interview-talking-points)

---

## Project Overview

RideIQ 2.0 is an end-to-end data science case study built on real NYC TLC Yellow Taxi data from January through March 2024. The project starts with raw data auditability, moves through anomaly-aware cleaning and business analytics, builds a leakage-safe forecasting table, evaluates both baseline and machine learning models, and then translates those forecasts into a simulated fleet-allocation decision layer.

The forecasting target is intentionally operational: hourly pickup demand by pickup zone. That grain matters because a citywide daily forecast is too coarse for driver positioning, while individual-trip prediction is a different product entirely. Zone-hour forecasting gives a useful middle layer for mobility operations.

A few principles shape the project:

- Strong baselines matter before machine learning claims.
- Diagnostics matter because average error can hide where a model fails.
- Allocation simulation adds decision-layer value beyond prediction alone.
- Route clustering adds descriptive business intelligence that forecasting does not capture on its own.

This is not framed as a production dispatch system. It is a rigorous local analytics platform and portfolio case study built to show honest modeling, careful data handling, and business reasoning.

---

## Business Problem

Taxi demand is highly uneven across boroughs, zones, hours, weekdays, and airport routes. A dispatcher or mobility platform needs to know:

- Where demand will occur
- When demand will peak
- How limited driver supply should be allocated
- Which routes behave similarly in volume, revenue, distance, and duration

The operational challenge is not just predicting demand. It is deciding what to do with that forecast under limited supply. RideIQ 2.0 addresses both layers:

- a forecasting layer for hourly zone-level demand
- a simulation layer for supply allocation
- a route intelligence layer for recurring route behavior

---

## Dataset

### Source Data

- NYC TLC Yellow Taxi Trip Records
- January 2024
- February 2024
- March 2024
- `taxi_zone_lookup.csv`
- NYC taxi-zone shapefile for geospatial context

### Scale

| Item | Value |
|---|---:|
| Raw trips | 9.55M |
| Taxi zones | 265 |
| Time span | 91 days |
| Hours per day | 24 |
| Zone-hour rows | 578,760 |

The feature table size comes directly from the complete zone-hour grid:

`91 days × 24 hours × 265 zones = 578,760 rows`

### Data Limitations

The TLC dataset is rich for trip-level demand analysis, but it does not include:

- actual available driver supply
- rider wait time
- cancellations
- driver IDs
- platform commission
- surge pricing

That means RideIQ 2.0 can simulate allocation decisions, but it cannot claim observed dispatch performance from real supply-side telemetry.

---

## Data Science Workflow

```mermaid
flowchart LR
    A["Raw TLC Data"] --> B["Data Audit"]
    B --> C["Cleaning & Anomaly Analysis"]
    C --> D["Business EDA"]
    D --> E["Zone-Hour Feature Engineering"]
    E --> F["Baseline Forecasting"]
    F --> G["ML Forecasting"]
    G --> H["Model Diagnostics"]
    H --> I["Fleet Allocation Simulation"]
    I --> J["Route Intelligence Clustering"]
    J --> K["Streamlit Dashboard + FastAPI Service"]
```

### 1. Raw Data Audit

- Loaded January, February, and March 2024 yellow taxi parquet files.
- Checked schema consistency, missing values, duplicates, invalid timestamps, and period leakage.
- Logged reproducible audit outputs to summary CSVs.

### 2. Cleaning and Operational Anomaly Analysis

- Separated clearly invalid records from suspicious-but-informative anomalies.
- Preserved non-positive distance and fare records for anomaly analysis rather than erasing them blindly.
- Documented cleaning decisions with business reasoning.

### 3. Business Analytics and EDA

- Framed EDA around business questions instead of generic plotting.
- Analyzed where demand is concentrated, when it peaks, and which routes and zones matter most.
- Produced reusable tables and figures for downstream reporting.

### 4. Zone-Hour Feature Engineering

- Built a complete hourly pickup grid across all taxi zones.
- Engineered lag, rolling, calendar, and cyclical features.
- Added explicit train, validation, and test split labels.

### 5. Baseline Forecasting

- Benchmarked zero, previous-hour, yesterday, last-week, zone-average, and borough-average baselines.
- Established honest performance expectations before any ML training.
- Focused evaluation on WAPE, MAE, RMSE, and sMAPE.

### 6. Machine Learning Forecasting

- Trained lightweight local models using leakage-safe engineered features.
- Compared ML models against the strongest baseline rather than a weak strawman.
- Selected the best model using validation WAPE only.

### 7. Model Diagnostics

- Broke error down by borough, hour, day of week, and demand bucket.
- Compared the best ML model against the strongest baseline by operational segment.
- Interpreted feature importance directionally, not causally.

### 8. Fleet Allocation Simulation

- Converted hourly demand forecasts into supply-allocation recommendations.
- Compared ML-guided allocation against simpler heuristics.
- Evaluated served demand, unmet demand, idle drivers, and service rate.

### 9. Route Intelligence Clustering

- Built route-level aggregates from realistic completed trips.
- Applied trip-level and route-level sanity filters to remove physically unrealistic artifacts.
- Clustered route behavior into interpretable route families.

### 10. Delivery Layer

- Exposed project outputs in a Streamlit dashboard.
- Added a FastAPI service for analytics summaries and feature-based forecasting.
- Packaged the project for GitHub, portfolio review, and technical interviews.

---

## Data Quality and Cleaning

The project treats auditability seriously. Cleaning choices were not framed as “drop anything unusual.” Instead, the workflow distinguishes between invalid records and operational anomalies worth analyzing separately.

### Core checks

- duplicate row detection
- invalid pickup/dropoff timestamps
- trips outside the Jan-Mar 2024 project period
- missing values by field
- non-positive distance, fare, and total amount checks
- missing `passenger_count`
- missing pickup and dropoff zone identifiers

### Cleaning logic

- Duplicate rows were removed because they inflate trip count and revenue.
- Invalid timestamps were removed because pickup after dropoff is physically impossible.
- Trips outside the project period were removed because they do not belong to the study window.
- Missing `passenger_count` was retained because the demand target counts pickups, not passenger volume.
- Non-positive distance and fare records were preserved in anomaly analysis rather than being globally erased.

### Why anomaly analysis stayed separate

Anomaly analysis was intentionally separated from demand forecasting because suspicious operational records can still be analytically useful. That preserves data-quality context without letting corrupted timestamps distort the modeling table.

### Route-clustering sanity filters

Route clustering required stricter filters because unrealistic distance, speed, duration, and fare-per-mile values can create fake route families. The clustering workflow therefore filters implausible trip-level route metrics before aggregation, then adds route-level sanity checks so clusters reflect actual route behavior rather than meter or GPS artifacts.

---

## Feature Engineering

The forecasting dataset is built at the hourly zone level, with one row per pickup zone per hour.

### Forecast target

- `pickup_count` = number of valid taxi pickups in a pickup zone during a given hour

### Why the complete zone-hour grid matters

The project does not keep only observed trips. It builds a full zone-hour grid so genuine zero-demand hours are represented as `pickup_count = 0`. That matters because missing zone-hours would hide true no-demand periods and bias downstream forecasting.

### Feature groups

#### Base columns

- `datetime_hour`
- `PULocationID`
- `pickup_borough`
- `pickup_zone`
- `service_zone`
- `pickup_count`

#### Calendar features

- hour
- day of week
- day name
- weekend flag
- month
- week of year
- rush-hour flag
- night flag
- business-hour flag

#### Cyclical encodings

- hour sine / cosine
- day-of-week sine / cosine

#### Lag features

- 1 hour
- 2 hours
- 3 hours
- 24 hours
- 168 hours

#### Rolling features

- 3 hour mean
- 6 hour mean
- 12 hour mean
- 24 hour mean
- 168 hour mean
- 24 hour standard deviation
- 168 hour standard deviation

### Leakage prevention

Leakage prevention is explicit in the design:

- rolling features are shifted so they use only past information
- future target values are never used in lag creation
- global aggregate features with leakage risk were excluded from ML training
- model selection was performed on validation WAPE, not test performance

### Split design

| Split | Date Range |
|---|---|
| Train | Jan 1, 2024 - Feb 29, 2024 |
| Validation | Mar 1, 2024 - Mar 17, 2024 |
| Test | Mar 18, 2024 - Mar 31, 2024 |

---

## Modeling Approach

### Baselines

RideIQ 2.0 starts with simple forecasting heuristics before any machine learning:

- zero baseline
- previous hour baseline
- same hour yesterday baseline
- same hour last week baseline
- zone average baseline
- borough average baseline

This is important because a forecasting system should beat meaningful temporal heuristics, not just outperform a trivial null model.

### ML models

- Ridge Regression
- Poisson Regression
- HistGradientBoosting
- Lightweight Random Forest

The final selected model was `random_forest_lightweight`, chosen using validation WAPE.

### Evaluation metrics

- MAE
- RMSE
- WAPE
- sMAPE

### Why WAPE over MAPE

WAPE was the most practical primary comparison metric because many zone-hour rows contain zero demand. MAPE becomes unstable or undefined around zeros, while WAPE remains interpretable at the aggregate level for operational demand forecasting.

---

## Results

### Forecasting Results

| Model | Split | WAPE | MAE | RMSE | Notes |
|---|---|---:|---:|---:|---|
| `same_hour_last_week_baseline` | Test | 21.3% | - | - | Strongest baseline |
| `random_forest_lightweight` | Test | 18.2% | - | - | Best ML model selected on validation WAPE |

Relative WAPE improvement over the strongest baseline: **14.6%**

### Fleet Allocation Results

| Strategy | Service Rate | Unmet Demand Rate | Idle Driver Rate |
|---|---:|---:|---:|
| ML forecast allocation | 82.0% | Best among evaluated strategies | 3.5% |
| Last-week allocation baseline | 81.0% | Higher than ML allocation | 4.7% |
| Historical average allocation | Lower than ML and last-week allocation | Higher | Higher |
| Equal allocation baseline | Lowest among compared strategies | Highest | Higher |

The improvement over last-week allocation is modest, but meaningful. That matters because last-week allocation is already a strong temporal baseline rather than an artificially weak comparison.

### Route Intelligence Results

| Cluster | Interpretation |
|---|---|
| Airport-linked high-revenue routes | Higher-value airport-connected trips dominated by major airport corridors |
| Downtown Manhattan urban connector routes | Dense urban connector routes concentrated in Manhattan demand corridors |
| Ultra-short high-volume Manhattan local routes | Very short, high-frequency local trips with strong Manhattan concentration |

---

## Model Diagnostics

The final ML layer was not judged only on one average error number. Diagnostics were used to understand where the model helps and where it remains weak.

- ML improved over the strongest baseline across high, medium, and low demand buckets.
- The model was strongest in dense Manhattan and major yellow-taxi corridors where recurring temporal structure is clearer.
- Percentage-based errors are more unstable in low-volume boroughs and low-activity zones.
- Zero-demand zone-hours remain difficult because the model sometimes predicts small positive demand where actual demand is zero.
- sMAPE remains high partly because zero-demand rows are common.
- Feature importance was dominated by `lag_1h_pickup_count`, `lag_168h_pickup_count`, and `lag_24h_pickup_count`.
- Feature importance should be interpreted as directional, not causal.

---

## Dashboard

The Streamlit dashboard presents the project as a recruiter-friendly analytics product using saved CSV outputs and figures rather than live model retraining.

### Executive Summary
*High-level project KPIs, forecasting performance, allocation impact, and route cluster snapshot.*

![Executive Summary](reports/screenshots/dashboard_executive_summary.png)

### Demand Analytics
*Demand concentration by borough, hour, weekday pattern, and top pickup zones.*

![Demand Analytics](reports/screenshots/dashboard_demand_analytics.png)

### Forecasting Performance
*Baseline comparison, ML comparison, and selected-model test performance.*

![Forecasting Performance](reports/screenshots/dashboard_forecasting_performance.png)

### Model Diagnostics
*Where ML improves over baseline and where zero-demand behavior still causes difficulty.*

![Model Diagnostics](reports/screenshots/dashboard_model_diagnostics.png)

### Fleet Allocation
*Decision-layer view of service rate, unmet demand, and idle driver tradeoffs.*

![Fleet Allocation](reports/screenshots/dashboard_fleet_allocation.png)

### Route Intelligence
*Interpretable route families and business-facing route summaries.*

![Route Intelligence](reports/screenshots/dashboard_route_intelligence.png)

### Limitations & Future Work
*An honest summary of what the project does not claim and where it can be extended next.*

![Limitations & Future Work](reports/screenshots/dashboard_limitations_future_work.png)

---

## FastAPI Service

The FastAPI layer exposes saved analytics outputs and the persisted best-model artifact through a lightweight local service.

### Exposed capabilities

- health check
- executive summary
- forecasting metrics
- allocation metrics
- top demand zones
- sample forecasts
- full-feature prediction endpoint
- route cluster outputs

### Important note on `/forecast/predict`

`POST /forecast/predict` requires a full engineered feature payload, including lag and rolling features. It is not a raw predictor from only zone and hour. That design is intentional because the selected model depends on historical feature context.

### Example endpoints

```text
GET /health
GET /summary/executive
GET /metrics/forecasting?split=test
GET /routes/clusters
POST /forecast/predict
```

Interactive API docs:

```text
http://127.0.0.1:8000/docs
```

![API Swagger Docs](reports/screenshots/api_swagger_docs.png)

---

## Project Structure

```text
rideiq-nyc/
├── src/
├── dashboard/
├── api/
├── notebooks/
├── reports/
├── docs/
├── models/
│   └── artifacts/
└── scripts/
```

### Folder guide

- `src/` - data pipeline, modeling, optimization, and route-intelligence scripts
- `dashboard/` - Streamlit business dashboard
- `api/` - FastAPI analytics and forecasting service
- `notebooks/` - narrative analysis notebooks by project phase
- `reports/` - generated tables, figures, screenshots, and case-study outputs
- `docs/` - technical, business, interview, and validation documentation
- `models/artifacts/` - saved best-model artifact and metadata
- `scripts/` - helper scripts such as automated screenshot capture

---

## How to Run

### Create environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Validate

```bash
python -m compileall src dashboard api
python dashboard/validate_dashboard_data.py
```

### Run dashboard

```bash
streamlit run dashboard/app.py
```

### Run API

```bash
uvicorn api.main:app --reload
```

### Open locally

```text
http://localhost:8501
http://127.0.0.1:8000/docs
```

---

## Limitations

- TLC data does not include actual driver supply.
- Fleet allocation uses a simulated 85% driver-supply assumption.
- Weather and event data are not yet integrated.
- The project does not implement a real-time streaming feature pipeline.
- TLC data does not include platform pricing, commission, cancellations, or rider wait time.
- Route clusters are descriptive, not causal.
- The prediction endpoint requires engineered lag and rolling features.
- The project is a local analytics and forecasting demo, not a claimed production dispatch system.

---

## Future Work

- Add weather and event features
- Add a real-time feature store
- Deploy Streamlit and FastAPI
- Add a map-based geospatial dashboard
- Add probabilistic forecasting
- Add model monitoring
- Extend to more months of TLC data
- Add external airport, event, and weather signals

---

## Interview Talking Points

- **Why replace synthetic data with real TLC data?**  
  Real TLC data makes the project materially stronger because it introduces actual reporting noise, operational anomalies, temporal structure, and geographic demand concentration.

- **Why use baselines before ML?**  
  Because honest forecasting work should prove that ML beats strong heuristics like same-hour-last-week before claiming business value.

- **How was leakage avoided?**  
  Through shifted rolling features, lag-only historical context, explicit split design, and exclusion of risky global aggregate features from ML training.

- **Why choose WAPE?**  
  Because zero-demand zone-hours are common, and WAPE is more stable and business-readable than MAPE in that setting.

- **What does the model do well?**  
  It performs best in dense, repetitive, high-volume taxi corridors where short-term and weekly demand structure is strongest.

- **Where does the model fail?**  
  It remains weaker on zero-demand and low-volume zone-hours, where small positive predictions can create unstable percentage errors.

- **How does the allocation simulation connect ML to business decisions?**  
  It turns a forecast into an operational recommendation under constrained supply, which is closer to how dispatch decisions are actually evaluated.

- **Why does the API prediction endpoint require lag features?**  
  Because the selected model is not a purely calendar-based predictor; it relies on engineered demand history as part of the forecasting signal.

---

If you are reviewing this repository as a recruiter, interviewer, or hiring manager, the heart of the project is not just the model score. It is the full workflow: real data audit, anomaly-aware cleaning, business-question-driven EDA, leakage-safe feature design, honest baseline comparison, interpretable diagnostics, decision-layer simulation, and polished delivery surfaces.
