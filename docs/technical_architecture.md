# Technical Architecture

## Folder Structure

```text
rideiq-nyc/
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|-- docs/
|-- notebooks/
|-- reports/
|   |-- figures/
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

## Data Flow Diagram

```mermaid
flowchart TD
    A["Raw TLC Trip Data<br/>Jan-Mar 2024 parquet files"] --> B["Step 1<br/>Raw Data Audit"]
    A --> C["Step 2<br/>Operational Anomaly Analysis"]
    A --> D["Step 3<br/>Business Analytics & EDA"]
    A --> E["Step 4<br/>Feature Engineering"]
    A --> H["Step 8<br/>Route Intelligence"]
    Z["Taxi Zone Lookup"] --> C
    Z --> D
    Z --> E
    Z --> H
    E --> F["Processed Feature Table<br/>hourly_zone_demand_features.parquet"]
    F --> G["Step 5<br/>Forecasting Baselines"]
    F --> I["Step 6<br/>ML Forecasting Models"]
    G --> J["Baseline Metrics Tables"]
    I --> K["Best Model Predictions"]
    K --> L["Step 7<br/>Fleet Allocation Optimization"]
    H --> M["Route Cluster Tables"]
    B --> N["Audit Summary Tables"]
    C --> O["Anomaly Summary Tables"]
    D --> P["Business Analytics Tables"]
    L --> Q["Allocation Metrics Tables"]
```

## Scripts and What Each Script Does

### `src/data/load_data.py`

Shared data-loading helpers for monthly TLC parquet files and lookup data.

### `src/data/audit_raw_data.py`

Runs the raw-data audit:

- loads Jan-Mar 2024 taxi files
- checks schemas and dtypes
- profiles missingness and duplicates
- checks invalid timestamps and out-of-period rows
- writes `raw_data_audit_summary.csv`

### `src/data/anomaly_analysis.py`

Creates operational anomaly flags, aggregates anomaly counts and rates by time,
geography, vendor, and payment type, and writes reproducible anomaly tables.

### `src/data/business_analytics.py`

Builds business-question-driven summary tables covering demand concentration,
peak timing, route concentration, revenue concentration, and zone variability.

### `src/features/build_demand_features.py`

Creates the reusable modeling dataset:

- complete hourly zone grid
- target `pickup_count`
- calendar and cyclical features
- leakage-safe lags
- shifted rolling features
- split labels

### `src/models/evaluation.py`

Shared forecasting metrics and evaluation helpers used across baseline and ML
model workflows.

### `src/models/notebook_utils.py`

Notebook-friendly helpers such as report loading and best-model selection to
avoid recomputing heavy workflows.

### `src/models/train_demand_baselines.py`

Evaluates baseline forecasting strategies on validation and test splits and
writes metrics and segmented error tables.

### `src/models/train_demand_models.py`

Trains efficient ML forecasting models, selects the best one using validation
WAPE, saves comparison tables, diagnostics, predictions, and feature
importance.

### `src/optimization/fleet_allocation.py`

Uses saved best-model predictions to simulate limited-supply driver allocation
strategies and compare service tradeoffs.

### `src/analysis/route_intelligence.py`

Builds route-level aggregates, applies route metric sanity filters, excludes
unknown and non-geocoded routes from clustering, runs KMeans route clustering,
and saves route-cluster outputs and figures.

## Notebooks and What Each Notebook Explains

### `notebooks/01_data_audit_cleaning.ipynb`

Explains the raw data audit and why each audit check matters.

### `notebooks/02_operational_anomaly_analysis.ipynb`

Explains the anomaly-analysis philosophy and shows where suspicious records
concentrate.

### `notebooks/03_business_analytics_eda.ipynb`

Answers business questions about demand, timing, hotspots, routes, and revenue.

### `notebooks/04_feature_engineering_demand_forecasting.ipynb`

Explains the zone-hour target, complete grid design, lags, rolling windows, and
split structure.

### `notebooks/05_demand_forecasting_baselines.ipynb`

Interprets saved baseline metrics and explains why baseline benchmarking comes
before ML.

### `notebooks/06_demand_forecasting_ml_models.ipynb`

Interprets saved ML outputs, compares the selected model with the strongest
baseline, and discusses diagnostics and limitations.

### `notebooks/07_fleet_allocation_optimization.ipynb`

Explains the simulated driver-allocation layer and compares allocation
strategies using saved prediction outputs.

### `notebooks/08_route_intelligence_clustering.ipynb`

Explains route aggregation, route sanity filters, unknown-route handling, and
cluster interpretation.

## Reproducible Run Order

Run from the project root:

```bash
python src/data/audit_raw_data.py
python src/data/anomaly_analysis.py
python src/data/business_analytics.py
python src/features/build_demand_features.py
python src/models/train_demand_baselines.py
python src/models/train_demand_models.py
python src/optimization/fleet_allocation.py
python src/analysis/route_intelligence.py
```

Then review the notebook sequence from `01` through `08` for interpretation and
presentation.
