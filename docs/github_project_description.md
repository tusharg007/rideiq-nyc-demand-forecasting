# GitHub Project Description

## Short Description

End-to-end NYC taxi demand forecasting, fleet allocation simulation, route
intelligence clustering, Streamlit dashboard, and FastAPI analytics service
built on real TLC data.

## Long Description

RideIQ 2.0 is a full data science portfolio project built on real NYC TLC
Yellow Taxi data from January through March 2024. The repository covers raw
data audit, anomaly analysis, business-question-driven EDA, leakage-safe demand
feature engineering, baseline forecasting, ML forecasting, simulated fleet
allocation, route intelligence clustering, a Streamlit dashboard, and a
FastAPI analytics service.

The project is intentionally honest about its scope: fleet allocation uses a
simulated supply constraint because TLC data does not include actual available
drivers, and route clusters are descriptive rather than causal. The goal is to
show a serious applied analytics workflow, not to overclaim production
dispatch readiness.

## Suggested GitHub Repo Topics

- data-science
- machine-learning
- forecasting
- time-series
- fastapi
- streamlit
- python
- nyc-taxi
- operations-research
- analytics-dashboard

## LinkedIn Project Post Draft

Built and packaged RideIQ 2.0, an end-to-end NYC taxi analytics project using
real TLC Yellow Taxi data from Jan-Mar 2024.

Highlights:

- audited and analyzed `9.55M` real taxi trips
- engineered a leakage-safe `578,760`-row hourly zone-level demand dataset
- improved forecasting from `21.3%` baseline test `WAPE` to `18.2%` with a
  lightweight Random Forest
- translated forecasts into a simulated allocation strategy with about `82.0%`
  service rate and `15,741` fewer unmet pickups than the strongest allocation
  baseline
- clustered route behavior into airport-linked, downtown connector, and
  short-hop Manhattan route families
- packaged the work into a Streamlit dashboard, FastAPI service, final case
  study, and recruiter-facing documentation

One thing I focused on was staying honest about limitations: the allocation
layer uses simulated supply because TLC data does not include actual available
drivers, and the route clusters are descriptive rather than causal.
