# Project Summary for Interviews

## 30-Second Explanation

RideIQ 2.0 is an end-to-end data science project built on real NYC TLC Yellow
Taxi data from January through March 2024. I used the data to audit quality,
analyze anomalies, build an hourly zone-level demand forecasting dataset,
compare strong forecasting baselines with ML models, simulate fleet allocation
decisions, and cluster recurring route types. The best ML model improved test
WAPE from about `21.3%` to `18.16%`, and the forecast-driven allocation
strategy improved simulated service rate over a strong last-week baseline.

## 2-Minute Explanation

The business problem was that taxi demand changes sharply by zone and hour, so
operators need better ways to predict demand, position limited drivers, and
understand route behavior. I rebuilt the project around real NYC TLC Yellow
Taxi data instead of synthetic data so the work reflected genuine data-quality
issues and realistic operational patterns.

I started with a raw-data audit and a separate anomaly-analysis layer to avoid
blind cleaning. Then I built a business-question-driven EDA phase to identify
where demand concentrates, when it peaks, and which zones and routes matter
most. For forecasting, I created a complete hourly zone-hour grid so zero
demand was represented explicitly, engineered leakage-safe lag and rolling
features, and split the data into train, validation, and test by time.

Before any ML, I evaluated historical baselines. The strongest one was same
hour last week, with about `21.3%` test WAPE. Then I trained efficient
scikit-learn models and selected `random_forest_lightweight` using validation
WAPE. It improved test WAPE to about `18.16%`. I then used the saved demand
predictions inside a fleet allocation simulation and showed that ML-informed
allocation modestly but meaningfully outperformed the last-week allocation
baseline. Finally, I added route intelligence by clustering realistic
pickup-dropoff routes into interpretable categories like airport-linked and
downtown connector routes.

## Technical Deep-Dive Explanation

The project is organized as a staged analytics workflow:

1. audit raw monthly parquet files and the TLC zone lookup
2. preserve suspicious records in anomaly analysis rather than deleting them
3. answer business questions through reusable EDA tables and figures
4. create an hourly zone-level demand table with a full zone-hour grid
5. engineer leakage-safe lags and shifted rolling features per zone
6. evaluate strong historical baselines before ML
7. train efficient local models and select by validation WAPE
8. use saved predictions for simulated fleet allocation
9. cluster realistic route-level features after sanity filters

Data leakage prevention mattered a lot. I used time-based train, validation,
and test splits. Lag and rolling features were computed separately by pickup
zone, and rolling windows were shifted so they used only prior demand. I also
excluded global aggregate demand features such as total Jan-Mar zone demand
from the ML model because they can leak future information when computed across
the full dataset.

The strongest ML result came from `random_forest_lightweight`, mainly driven by
`lag_1h_pickup_count`, `lag_168h_pickup_count`, and `lag_24h_pickup_count`.
That improvement was meaningful, but I kept the interpretation honest: the
model still struggles on zero-demand hours, and the allocation layer relies on
a simulated supply constraint because TLC data does not contain actual available
driver counts.

## Why Synthetic Data Was Replaced with Real Data

The earlier synthetic-data framing made it easier to prototype structure, but
it could not answer whether the workflow held up against real operational data.
I replaced it with real TLC data so the project had:

- genuine missingness and anomaly patterns
- realistic geographic concentration
- real zero-demand and peak-demand behavior
- honest benchmark difficulty
- business interpretation grounded in actual observed trips

That change made the project more credible for interviews because the tradeoffs,
quality issues, and performance numbers now come from a real public dataset.

## Why Baselines Mattered

Baselines mattered because the forecasting problem already has strong temporal
structure. If ML cannot beat a same-hour-last-week heuristic, then the added
complexity is hard to justify.

The strongest baseline was:

- `same_hour_last_week_baseline`
- validation WAPE: about `22.5%`
- test WAPE: about `21.3%`

By establishing that benchmark first, the later ML gains became much more
trustworthy.

## Clear Explanation of Data Leakage Prevention

- time-based split: train = Jan-Feb, validation = Mar 1-17, test = Mar 18-31
- complete zone-hour grid built before feature creation
- lag features computed within each pickup zone only
- rolling features shifted so they use only past rows
- leakage-risk global aggregate features excluded from ML training
- best model chosen using validation WAPE, not test metrics

## Where the Model Failed

- it sometimes predicts small positive demand when actual demand is zero
- percentage-style error metrics become unstable in low-volume zones and
  boroughs
- `sMAPE` looks harsh because zero-demand hours are common
- the model is strongest where there is stable recurring demand, and weaker in
  sparse or abrupt-demand contexts

## 10 Likely Interview Questions and Strong Answers

### 1. Why did you use real TLC data instead of synthetic data?

Synthetic data is helpful early for scoping, but it hides the real issues that
matter in analytics work. Real TLC data let me handle genuine anomalies,
missingness, geographic concentration, and realistic forecasting difficulty.

### 2. Why did you separate anomaly analysis from cleaning?

Because not every unusual record is obviously wrong. I wanted a documented
review layer so suspicious rows could be analyzed before deciding whether they
should be removed from specific downstream tasks.

### 3. What was your forecasting target?

Hourly pickup count by pickup zone. Each row in the modeling table represents a
zone-hour combination, including zero-demand hours.

### 4. Why was a complete zone-hour grid important?

If I kept only observed trips, missing zone-hours would silently disappear and
the model would never learn what zero demand looks like. The complete grid makes
the target operationally realistic.

### 5. How did you prevent leakage?

I used time-based splits, per-zone lag features, shifted rolling windows, and I
excluded global aggregate features from the ML policy because they could leak
future demand if computed across the full dataset.

### 6. Why was same-hour-last-week such a strong baseline?

Taxi demand has strong weekly seasonality. The same hour last week captures
both hour-of-day and day-of-week structure, so it is a meaningful benchmark for
this use case.

### 7. What was the best model?

`random_forest_lightweight`, selected using validation WAPE. It improved test
WAPE from about `21.3%` to `18.16%`.

### 8. Where did the model help most?

It improved over the strongest baseline across high, medium, and low demand
buckets, and it was especially helpful in high-demand rows where operational
positioning matters most.

### 9. Where did the model still struggle?

Zero-demand hours remain hard because the model sometimes predicts small
positive demand. Also, low-volume geographies make percentage-style errors
unstable.

### 10. Is the fleet allocation result a real optimization claim?

It is a simulated decision layer, not a claim of production dispatch accuracy.
TLC data does not include actual available driver supply, so I used a
documented `85%` supply-ratio assumption to compare allocation strategies.
