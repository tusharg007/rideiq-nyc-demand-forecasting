# Data Cleaning Decisions

This document records the current raw-data handling decisions for RideIQ 2.0.
The project uses January-March 2024 NYC TLC Yellow Taxi data and separates
clearly invalid records from operational anomalies that may still carry signal.

The goal is to preserve auditability, avoid premature assumptions, and keep a
clear distinction between:

- records that should be removed from future modeling datasets because they are
  structurally invalid
- records that should be retained for operational anomaly analysis because they
  may reflect real process issues, reporting edge cases, or data collection
  behavior worth understanding

## Current Decisions

### Remove from future cleaned modeling datasets

`Duplicate rows`
Remove because they inflate demand and revenue.

`Invalid timestamps`
Remove because pickup after dropoff is physically impossible.

`Trips outside Jan-Mar 2024`
Remove because they are corrupted or misplaced records relative to the project
period.

### Keep for anomaly analysis

`Missing passenger_count`
Keep because demand forecasting counts trips, not passengers.

`Missing Airport_fee`
Keep because many trips are not airport-related.

`Missing RatecodeID / store_and_fwd_flag`
Keep and evaluate later because these fields may be incomplete without making
the full trip unusable for operational analysis.

`trip_distance <= 0`
Keep for operational anomaly analysis. Do not assume these are cancellations.

`fare_amount <= 0`
Keep for operational anomaly analysis. Do not assume these represent no-revenue
rides.

`total_amount <= 0`
Keep for operational anomaly analysis because they may indicate pricing,
adjustment, or reporting irregularities that deserve review before any removal.

## Workflow Implication

Step 1 established the raw data audit baseline.

Step 2 extends that work by creating explicit anomaly flags, analyzing where
those flags cluster across time, vendor, and geography, and preserving those
patterns in summary tables and figures.

This means RideIQ 2.0 does not treat all suspicious rows as disposable noise.
Instead, it documents which records are clearly invalid and which records are
operationally unusual enough to deserve separate analysis before later modeling
datasets are built.
