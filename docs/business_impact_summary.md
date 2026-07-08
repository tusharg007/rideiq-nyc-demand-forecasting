# Business Impact Summary

## Forecasting Impact

RideIQ 2.0 shows that hourly zone-level taxi demand can be forecast more
accurately than with a strong historical heuristic alone.

Key forecasting results:

- strongest baseline: `same_hour_last_week_baseline`
- baseline test `WAPE`: about `21.3%`
- best ML model: `random_forest_lightweight`
- ML test `WAPE`: about `18.16%`
- relative improvement over the strongest baseline: about `14-15%`

Business meaning:

- better forecasts can improve where drivers are positioned before demand peaks
- improvement matters most in high-demand zones and hours, where under-position
  mistakes are costly
- the value is not just lower error on paper, but better inputs for downstream
  resource decisions

## Allocation Impact

Forecasts are only useful if they improve decisions. RideIQ therefore added a
fleet allocation simulation using saved best-model predictions.

Important assumption:

- TLC data does not provide actual available driver supply
- supply was simulated as `85%` of actual citywide hourly demand

Test allocation results:

- ML forecast allocation service rate: about `82.02%`
- last-week allocation baseline service rate: about `81.03%`
- unmet-demand reduction versus last-week allocation: `15,741` pickups
- relative unmet-demand reduction versus last-week allocation: about `5.23%`
- idle driver rate improved from about `4.67%` to `3.50%`

Why this matters to fleet operators:

- even modest forecast gains can translate into thousands of better-served trips
- the last-week allocation baseline was already strong, so beating it is
  operationally meaningful
- the ML strategy improved both service rate and idle-driver efficiency

## Route Intelligence Impact

The route-intelligence layer adds a descriptive operating view that forecasting
alone cannot provide.

It identified interpretable route groups such as:

- airport-linked high-revenue routes
- downtown Manhattan urban connector routes
- ultra-short high-volume Manhattan local routes

Why this matters to fleet operators:

- it helps frame where airport-linked flows differ from dense urban local trips
- it highlights route categories with different distance, duration, and volume
  behavior
- it supports operations and planning conversations with more structure than a
  flat list of top routes

## Limitations of Business Claims

This project supports thoughtful operational discussion, but some claims must be
kept deliberately narrow.

- allocation results are simulated because actual available driver supply is not
  included in the TLC dataset
- route clusters are descriptive, not causal
- the project does not estimate profitability, driver earnings, or customer
  wait times
- the dataset covers Jan-Mar 2024 only, not a full year
- model improvement does not automatically imply production dispatch readiness

## Why This Matters to Fleet Operators

Fleet operators need more than raw trip totals. They need a structured view of:

- where demand concentrates
- when it peaks
- how much better a forecast can be than simple heuristics
- how forecasts can inform driver allocation under scarcity
- what kinds of routes dominate operational behavior

RideIQ 2.0 shows how those layers can connect inside one reproducible workflow,
while staying honest about what the data can and cannot prove.
