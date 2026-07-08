# Resume Bullets

## Data Scientist Version

- Built an end-to-end NYC taxi demand forecasting and operations analytics
  project using `9.55M` real TLC trips, engineering a leakage-safe
  `578,760`-row hourly zone-level feature table for demand modeling.
- Benchmarked historical forecasting baselines and improved test `WAPE` from
  `21.3%` to `18.2%` with a lightweight Random Forest, a relative improvement
  of about `14.6%`.
- Translated forecasts into a simulated fleet-allocation decision layer that
  achieved about `82.0%` service rate and reduced unmet demand by `15,741`
  pickups versus a strong last-week allocation baseline.
- Clustered route behavior into interpretable airport-linked, downtown
  connector, and short-hop Manhattan route families to complement forecasting
  with descriptive route intelligence.

## Data Analyst Version

- Analyzed `9.55M` NYC taxi trips and built a business-question-driven
  analytics workflow covering demand concentration, revenue patterns, anomaly
  review, route behavior, and operational tradeoffs.
- Created reusable summary tables, case-study documentation, and a local
  Streamlit dashboard to present forecasting, allocation, and route-intelligence
  results in a recruiter-friendly format.
- Quantified forecasting performance with honest benchmark comparison, showing
  an improvement from `21.3%` baseline test `WAPE` to `18.2%` ML test `WAPE`.
- Converted analytics outputs into business-facing operations insights,
  including a simulated allocation strategy that reduced unmet demand by
  `15,741` pickups.

## ML Engineer Version

- Engineered a leakage-safe hourly demand forecasting pipeline on `578,760`
  zone-hour rows with zone-specific lags, shifted rolling features, and
  time-based train, validation, and test splits.
- Compared baseline heuristics and scikit-learn models, selecting a lightweight
  Random Forest that improved test `WAPE` from `21.3%` to `18.2%`.
- Persisted the selected model artifact and metadata for reuse in a local
  FastAPI prediction service, while documenting the lag/rolling-feature
  limitation for live inference.
- Built downstream evaluation and diagnostics layers covering borough, hour,
  demand-bucket, and route-cluster segmentation.

## Backend + AI Engineer Version

- Built a lightweight FastAPI analytics and forecasting service over saved
  machine-learning and business-intelligence artifacts, exposing health,
  summary, forecasting, allocation, and route endpoints.
- Packaged a local Streamlit dashboard and FastAPI backend around a full NYC
  taxi data-science workflow using `9.55M` trips and a persisted best-model
  artifact.
- Delivered an end-to-end applied ML product surface with artifact-backed APIs,
  recruiter-facing documentation, and a dark-theme analytics dashboard.
- Supported forecast-driven operational storytelling with measured gains:
  `18.2%` ML test `WAPE`, `82.0%` simulated service rate, and `15,741`
  fewer unmet pickups than the strongest allocation baseline.
