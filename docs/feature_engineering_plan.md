# Feature Engineering Plan

RideIQ 2.0 Phase 4 creates a reusable hourly zone-level demand forecasting
dataset. The business objective is to forecast the number of taxi pickups in
each NYC taxi zone for each hour so fleet operators can position drivers before
demand materializes.

## Forecasting Target

Each row represents one:

- pickup zone
- hourly timestamp

Target:

- `pickup_count`: the number of valid taxi pickups in that pickup zone during
  that hour

## Why a Complete Zone-Hour Grid Matters

Observed taxi trips only tell us when a pickup happened. A forecasting dataset
also needs to represent the hours when no pickup happened.

If missing zone-hours are silently dropped:

- true zero-demand periods disappear
- lag features become misleading
- model evaluation becomes biased toward active periods
- future operational planning becomes less reliable

For that reason, this phase builds a complete zone-hour grid from
`2024-01-01 00:00:00` through `2024-03-31 23:00:00` for every taxi zone in the
lookup table, then fills missing observed demand with `pickup_count = 0`.

## Cleaning Policy Before Aggregation

- Remove duplicate rows.
- Remove invalid timestamp rows.
- Remove trips outside Jan-Mar 2024.
- Keep non-positive fare and distance trips for demand counting if the pickup
  event itself is valid.
- Keep rows with missing `passenger_count`.
- Join pickup zone metadata from `taxi_zone_lookup.csv`.

This policy reflects the fact that demand forecasting is about counting valid
pickup events, not only revenue-positive trips.

## Feature Groups

### Base columns

- `datetime_hour`
- `PULocationID`
- `pickup_borough`
- `pickup_zone`
- `service_zone`
- `pickup_count`

### Calendar features

- `hour`
- `day_of_week`
- `day_name`
- `is_weekend`
- `month`
- `week_of_year`
- `is_rush_hour`
- `is_night`
- `is_business_hour`

### Cyclical features

- `hour_sin`, `hour_cos`
- `day_of_week_sin`, `day_of_week_cos`

These encode repeating time structure without implying that hour `23` is far
away from hour `0`.

### Lag features

Built separately for each pickup zone:

- `lag_1h_pickup_count`
- `lag_2h_pickup_count`
- `lag_3h_pickup_count`
- `lag_24h_pickup_count`
- `lag_168h_pickup_count`

These allow a future forecasting model to learn short-term persistence,
day-over-day repetition, and weekly repetition.

### Rolling features

Also built separately for each pickup zone and shifted to use only past
information:

- `rolling_3h_mean`
- `rolling_6h_mean`
- `rolling_12h_mean`
- `rolling_24h_mean`
- `rolling_168h_mean`
- `rolling_24h_std`
- `rolling_168h_std`

The shift is critical. Without it, the current hour's target would leak into
its own predictors.

## Leakage Warning for Context Features

The dataset includes exploratory context features:

- `zone_total_pickups_jan_mar`
- `zone_average_hourly_pickups`
- `zone_demand_rank`
- `borough_average_hourly_pickups`

These are useful for exploratory modeling and baseline analysis, but they are
not production-safe if computed over the full Jan-Mar dataset before splitting.

For production modeling:

- recompute these features using training data only
- apply any fitted encoders or aggregate mappings to validation and test data
- avoid using future information when creating historical features

## Split Design

The feature table includes a `split` column:

- `train`: `2024-01-01` to `2024-02-29`
- `validation`: `2024-03-01` to `2024-03-17`
- `test`: `2024-03-18` to `2024-03-31`

This preserves temporal order and supports leakage-safe model development in
the next phase.
