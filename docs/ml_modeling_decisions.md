# ML Modeling Decisions

RideIQ 2.0 Phase 6 asks a practical question: does machine learning improve
hourly zone-level pickup forecasting enough to justify more complexity than a
strong historical baseline?

## Why ML Happens After Baselines

Phase 5 established `same_hour_last_week_baseline` as the strongest simple
benchmark. That baseline is not a formality. It is the reference point every
Phase 6 model must beat honestly.

`random_forest_lightweight` was selected using validation WAPE, not test
performance.

## Exact Leakage-Safe Features Used

The ML models use only the following features from the Phase 4 feature table.

Numeric and calendar features:

- `hour`
- `day_of_week`
- `is_weekend`
- `month`
- `week_of_year`
- `is_rush_hour`
- `is_night`
- `is_business_hour`
- `hour_sin`
- `hour_cos`
- `day_of_week_sin`
- `day_of_week_cos`

Lag features:

- `lag_1h_pickup_count`
- `lag_2h_pickup_count`
- `lag_3h_pickup_count`
- `lag_24h_pickup_count`
- `lag_168h_pickup_count`

Shifted rolling features:

- `rolling_3h_mean`
- `rolling_6h_mean`
- `rolling_12h_mean`
- `rolling_24h_mean`
- `rolling_168h_mean`
- `rolling_24h_std`
- `rolling_168h_std`

Categorical zone metadata:

- `PULocationID`
- `pickup_borough`
- `service_zone`

## Exact Features Excluded Due to Leakage Risk

The following global aggregate features are excluded from ML training:

- `zone_total_pickups_jan_mar`
- `zone_average_hourly_pickups`
- `zone_demand_rank`
- `borough_average_hourly_pickups`

## Why Global Aggregate Features Were Excluded

Those fields summarize demand behavior across the full Jan-Mar 2024 window. If
they were used directly in supervised forecasting, the model could learn from
information that would not be available at prediction time.

That makes them acceptable for exploratory profiling, but risky for honest
forecasting unless they are recomputed from training data only inside each
temporal fold.

## Why the Test Set Is Used Only After Validation Selection

The test split is reserved for one purpose: final holdout evaluation after
model selection is already complete.

The sequence is:

1. fit candidate models on the training split
2. compare them on the validation split
3. select the best model using validation WAPE
4. evaluate that selected model once on the test split

This keeps the test set from influencing model choice and makes the reported
test metrics more credible.

## What the Selected Model Achieved

`random_forest_lightweight` was selected using validation WAPE.

On the held-out test split, WAPE improved from about `21.3%` for
`same_hour_last_week_baseline` to about `18.16%` for the selected ML model.

That is a real improvement, but not a reason to overclaim. The baseline remains
strong, and the ML gain should be judged in business terms.

## Where the Model Works Well and Where It Fails

The diagnostics show a mixed but useful picture.

Where the model works well:

- it improves over the same-hour-last-week baseline across high, medium, and
  low demand buckets
- on the test split, high-demand WAPE improves from about `17.68%` to about
  `14.84%`
- the improvement is especially meaningful in busy operating periods, where
  forecasting quality matters most for fleet positioning

Where the model fails:

- it struggles on zero-demand zone-hours because it sometimes predicts small
  positive demand when actual demand is zero
- WAPE is not meaningful for zero-demand-only groups because the actual total is
  zero, so those groups need to be interpreted through absolute error and
  prediction behavior instead
- `sMAPE` remains high for the tree model because zero-demand zone-hours are
  common, which makes percentage-style error measures volatile

## Borough-Level Interpretation

Absolute forecasting error is strongest in Manhattan and Queens because those
boroughs carry large demand volume and more operational complexity.

Percentage-style errors are much less stable in low-volume boroughs or special
zones such as Staten Island, EWR, and the Bronx. Small absolute misses can look
 disproportionately large when actual demand volume is small.

That means borough-level WAPE should be read together with volume context, not
 in isolation.

## Feature Importance Note

Feature importance for `random_forest_lightweight` is directional, not causal.

The model is driven mainly by:

- `lag_1h_pickup_count`
- `lag_168h_pickup_count`
- `lag_24h_pickup_count`

That pattern is sensible for hourly taxi demand because it reflects short-term
momentum plus daily and weekly repetition.

## Business Interpretation

The business takeaway is that ML adds value beyond a strong seasonal baseline,
especially in high-demand operating conditions where better forecasts are more
 actionable.

At the same time, the model still has a clear weakness in sparse and true
zero-demand periods. That matters operationally because overpredicting quiet
zones can still lead to inefficient driver positioning.

So the right conclusion is not that the forecasting problem is solved. The
honest conclusion is that ML has earned the next phase because it improves on
the strongest baseline, but the remaining failure modes are still visible and
important.
