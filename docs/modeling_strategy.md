# Modeling Strategy

RideIQ 2.0 Phase 5 establishes honest benchmark performance before any advanced
machine learning model is trained.

## Why Baselines Matter

Baselines answer a simple question:

- how hard is the forecasting problem before model complexity is introduced?

If a more advanced model cannot beat simple historical heuristics, then the
pipeline is not yet solving a meaningful forecasting task.

## Forecasting Setup

The modeling dataset comes from the Phase 4 hourly zone-level feature table:

- target: `pickup_count`
- grain: one pickup zone per hour
- train split: `2024-01-01` to `2024-02-29`
- validation split: `2024-03-01` to `2024-03-17`
- test split: `2024-03-18` to `2024-03-31`

## Baselines Included

- `zero_baseline`
- `previous_hour_baseline`
- `same_hour_yesterday_baseline`
- `same_hour_last_week_baseline`
- `zone_average_baseline`
- `borough_average_baseline`

The lag-based baselines use historical lag features that already exist in the
feature table.

The zone and borough average baselines are computed from the training split
only, then applied to validation and test rows. This keeps them conceptually
simple while avoiding future leakage.

## Why MAPE Is Not the Primary Metric

MAPE behaves poorly when actual demand is zero, and zero-demand zone-hour rows
are common in this project by design.

For that reason, Phase 5 emphasizes:

- `MAE`
- `RMSE`
- `WAPE`
- `sMAPE`

These are more stable for sparse demand forecasting than standard MAPE.

## Leakage Guardrails

This phase does not train statistical or machine-learning models.

Leakage guardrails:

- validation and test predictions do not use their own targets
- lag-based baselines use only historical demand already encoded in the feature
  table
- zone and borough average baselines are recomputed from train rows only
- predictions are clipped at zero so negative demand is not produced

## What This Phase Should Tell Us

Before moving to advanced models, the baseline comparison should clarify:

- whether short-term persistence beats static averages
- whether daily or weekly seasonality is stronger
- whether baseline error is concentrated in specific boroughs, times of day, or
  demand buckets
- whether high-volume zones behave differently from sparse zones

These findings shape the next modeling step far better than training a complex
model too early.
