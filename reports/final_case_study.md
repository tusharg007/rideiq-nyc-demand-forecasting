# RideIQ 2.0 Final Case Study

## 1. Executive Summary

RideIQ 2.0 is a complete data science case study built on real NYC TLC Yellow
Taxi Jan-Mar 2024 trip data. The project moves from raw-data audit and anomaly
review through business analytics, demand forecasting, fleet allocation, and
route intelligence. The goal is practical: help fleet operators understand
where demand concentrates, forecast hourly pickups by zone, simulate better
driver allocation decisions, and describe recurring route behavior without
overclaiming causal or production-ready certainty.

The strongest simple benchmark was the `same_hour_last_week_baseline`, which
reached about `21.3%` test `WAPE`. The best ML model,
`random_forest_lightweight`, reduced test `WAPE` to about `18.16%`, an
improvement of roughly `14-15%` relative. Those forecasts then supported a
fleet allocation simulation where the ML-based strategy achieved about `82.02%`
test service rate versus `81.03%` for the last-week allocation baseline, while
reducing unmet demand by `15,741` pickups.

## 2. Business Context

Taxi operations are a time-and-location problem. Demand changes sharply by hour
and geography, and simple manual planning leaves money and service quality on
the table. A useful decision-support workflow needs to answer at least three
questions:

- where will demand appear next
- how should limited drivers be positioned
- what route patterns matter operationally

RideIQ 2.0 approaches those questions as a staged workflow rather than a single
modeling exercise.

## 3. Dataset and Scope

The project uses real NYC TLC Yellow Taxi data for:

- January 2024
- February 2024
- March 2024

Reference data:

- `taxi_zone_lookup.csv`

Scope:

- raw trip volume: about `9.55M`
- analysis trip count after duplicate, timestamp, and period cleaning:
  `9,551,326`
- modeling grain: one pickup zone by one hour
- feature table size: `578,760` zone-hour rows

This project intentionally does not claim year-round generalization, live
dispatch capability, or observed driver-supply optimization.

## 4. Data Quality Audit

The first phase established a reproducible raw-data audit before any cleaning
decisions were made. It checked:

- file shapes by month
- schemas and dtypes
- missing values
- duplicate rows
- invalid pickup and dropoff timestamps
- non-positive trip distance
- non-positive fare and total amount
- missing or non-positive passenger count
- missing pickup and dropoff location IDs
- trips outside the Jan-Mar 2024 project window
- taxi zone lookup structure and borough distribution

This mattered because the downstream work depends heavily on timestamps,
location IDs, distance, and fare fields being interpretable enough for
aggregation and modeling.

## 5. Anomaly Analysis

Instead of deleting every suspicious record immediately, RideIQ created a
separate anomaly-analysis layer. Operational anomaly flags included:

- zero or negative distance
- zero or negative fare
- zero or negative total amount
- invalid timestamps
- trips outside the project period
- missing passenger count

The anomaly review showed that suspicious records were not dominant, but they
were common enough to deserve explicit handling. For example:

- any operational anomaly affected about `11.26%` of raw trips
- missing passenger count affected about `8.98%`
- zero or negative distance affected about `2.26%`
- zero or negative fare affected about `1.46%`

This separation made the later cleaning policy more defensible: clearly invalid
records were removed when necessary, but not every unusual record was treated as
garbage.

## 6. Business Analytics Insights

The EDA phase was structured around business questions rather than a generic
plotting checklist.

Initial observations included:

- demand is heavily concentrated in Manhattan
- peak pickup hour was `18`
- weekend share was about `28.4%`
- March 2024 was the largest demand month in the project window
- Manhattan also dominated total revenue

This phase shaped later forecasting design by confirming strong hourly patterns,
weekday versus weekend differences, borough asymmetry, and zone-level demand
volatility.

## 7. Feature Engineering

The forecasting target was:

- `pickup_count = number of valid taxi pickups in a zone during an hour`

The feature-engineering phase built a complete zone-hour grid so true
zero-demand periods were represented explicitly instead of disappearing from the
dataset.

Feature groups included:

- calendar features
- cyclical hour and weekday features
- zone-specific lag features
- shifted rolling demand features

Key quality checks:

- unique pickup zones represented: `265`
- full hourly coverage from `2024-01-01 00:00:00` to `2024-03-31 23:00:00`
- no duplicate zone-hour rows
- no missing `pickup_count`
- zero-demand rows present: `337,915`

This phase also documented leakage-risk global aggregate features and kept them
out of the ML forecasting policy for honest model comparison.

## 8. Forecasting Baselines

Before training ML models, the project evaluated practical historical
benchmarks:

- zero baseline
- previous hour baseline
- same hour yesterday baseline
- same hour last week baseline
- zone average baseline
- borough average baseline

The strongest baseline was `same_hour_last_week_baseline`:

- validation `WAPE`: about `22.5%`
- test `WAPE`: about `21.3%`

That result is important because it shows the forecasting problem already has a
strong temporal heuristic. Any ML improvement needed to beat a serious
benchmark, not a weak straw man.

## 9. ML Model Results

The ML phase compared:

- `ridge_regression`
- `poisson_regression`
- `hist_gradient_boosting`
- `random_forest_lightweight`

The selection rule was simple and honest:

- choose the best model using validation `WAPE`
- only then report its test performance

Winner:

- best validation model: `random_forest_lightweight`
- validation `WAPE`: about `17.82%`
- test `WAPE`: about `18.16%`

Compared with the strongest baseline:

- baseline test `WAPE`: about `21.3%`
- ML test `WAPE`: about `18.16%`
- relative improvement: about `14-15%`

## 10. Model Diagnostics

The diagnostics were intentionally candid.

Where the model worked well:

- it improved over the same-hour-last-week baseline across high, medium, and
  low demand buckets
- it was especially useful on high-demand rows, where test `WAPE` improved from
  about `17.68%` to about `14.84%`
- borough-level performance was strongest in high-volume geographies such as
  Manhattan and Queens

Where it struggled:

- zero-demand zone-hours remain difficult because the model sometimes predicts
  small positive demand when actual demand is zero
- `WAPE` is not meaningful for zero-demand-only groups because actual total
  demand is zero
- `sMAPE` stays high for the tree model because zero-demand rows are common
- percentage-style errors are unstable in lower-volume geographies such as
  Staten Island, EWR, and the Bronx

Feature importance suggested the model was driven mainly by:

- `lag_1h_pickup_count`
- `lag_168h_pickup_count`
- `lag_24h_pickup_count`

These importances were treated as directional rather than causal.

## 11. Fleet Allocation Optimization

Forecasting alone is not the business decision. The project therefore added a
fleet allocation layer that translated demand predictions into driver
positioning recommendations under simulated limited supply.

Important assumption:

- TLC data does not include actual available driver supply
- driver supply was therefore simulated at `85%` of actual hourly citywide
  demand

Strategies compared:

- equal allocation baseline
- historical average allocation baseline
- last-week allocation baseline
- ML forecast allocation

Test results:

- ML forecast allocation service rate: about `82.02%`
- last-week allocation baseline service rate: about `81.03%`
- unmet-demand reduction versus last-week allocation: `15,741` pickups
- relative unmet-demand reduction versus last-week allocation: about `5.23%`
- ML also reduced idle driver rate from about `4.67%` to about `3.50%`

The gain over last-week allocation is modest, but meaningful, because the
last-week strategy is already a strong temporal baseline.

## 12. Route Intelligence Clustering

The route-intelligence phase aggregated cleaned pickup-dropoff pairs into
route-level metrics and used KMeans clustering to describe recurring route
types.

Important safeguards:

- unrealistic trip-level rows were filtered using distance, duration, speed,
  and fare-per-mile sanity checks
- unknown and non-geocoded routes were excluded from clustering only, not
  deleted globally from the project
- routes also had to clear a minimum trip threshold before clustering

Selected clustering result:

- route count before threshold: `36,209`
- routes removed due to unknown or non-geocoded geography: `721`
- routes after unknown-zone filter: `35,488`
- routes meeting threshold: `4,506`
- selected `k`: `3`

Interpretable cluster themes included:

- airport-linked high-revenue routes
- downtown Manhattan urban connector routes
- ultra-short high-volume Manhattan local routes

These clusters are descriptive summaries of route behavior, not proof of
causal route classes.

## 13. Limitations

- the project covers only one quarter of data
- actual driver availability is not observed, so allocation uses a simulated
  supply constraint
- route clusters are descriptive, not causal
- the feature table reflects historical TLC trips, not broader supply-side or
  rider-side context such as weather, events, or wait times
- the ML improvement is real, but it does not by itself imply dispatch-system
  readiness

## 14. Future Improvements

- extend the time window across more seasons
- add exogenous demand drivers such as weather and events
- use rolling-origin backtesting over longer windows
- tune tree-based models more systematically
- incorporate richer operational constraints into allocation
- add an interactive dashboard and API layer for delivery

## 15. Interview-Ready Talking Points

- I replaced synthetic data with real TLC trip data so the project reflected
  real operational messiness, not toy assumptions.
- I separated anomaly analysis from cleaning so suspicious records were reviewed
  explicitly instead of dropped reflexively.
- I made the forecasting dataset leakage-safe by using zone-specific lags,
  shifted rolling features, and time-based splits.
- I established strong baselines before training ML, which made the model
  comparison more honest.
- I treated forecasting as one layer of a broader decision-support workflow,
  then showed how forecasts could improve simulated allocation decisions.
- I kept the route-clustering interpretation cautious by excluding unknown
  geography from clustering and treating clusters as descriptive summaries.
