# Fleet Allocation Strategy

RideIQ 2.0 Phase 7 turns demand forecasts into operational allocation
recommendations.

## Why This Phase Exists

Forecasting alone is not the end decision. Fleet operators need to decide how
to position a limited number of drivers across zones before demand arrives.

This phase creates a simple optimization-style simulation layer that translates
predicted hourly demand into driver allocation recommendations.

## Important Simulation Assumption

The NYC TLC trip dataset does not contain observed driver supply by zone and
hour.

Because of that, this phase uses a simulation assumption:

- `supply_ratio = 0.85`

For each citywide hour:

- total available drivers = `round(actual total demand * supply_ratio)`

Example:

- if actual citywide demand in an hour is `10,000` pickups
- simulated available drivers = `8,500`

This 85% driver-supply assumption is simulated because TLC does not provide
actual available driver supply.

## Allocation Strategies Compared

Phase 7 compares the following strategies:

1. `equal_allocation_baseline`
   Distribute drivers equally across all active zones.

2. `historical_average_allocation_baseline`
   Allocate drivers in proportion to each zone's average hourly training demand.

3. `last_week_allocation_baseline`
   Allocate drivers in proportion to same-hour-last-week demand.

4. `ml_forecast_allocation`
   Allocate drivers in proportion to the Phase 6 best-model forecast.

## Decision-Layer Result

`ml_forecast_allocation` achieved the best overall service rate on both
validation and test.

On the test split:

- `ml_forecast_allocation` service rate was about `82.02%`
- `last_week_allocation_baseline` service rate was about `81.03%`
- unmet demand was reduced by `15,741` pickups versus last-week allocation
- relative unmet-demand reduction versus last-week allocation was about `5.23%`
- idle driver rate improved from about `4.67%` to about `3.50%`

That improvement is modest, but meaningful. The right comparison point here is
not a weak heuristic. It is `last_week_allocation_baseline`, which is already a
strong temporal baseline.

## Operational Interpretation of the Metrics

For each strategy, the simulation calculates:

- `total_actual_demand`
- `total_allocated_drivers`
- `served_demand`
- `unmet_demand`
- `idle_drivers`
- `service_rate`
- `unmet_demand_rate`
- `idle_driver_rate`

Interpretation:

- higher `service_rate` is better
- lower `unmet_demand_rate` is better
- lower `idle_driver_rate` is better

These metrics make the tradeoff visible between under-allocation and wasted
driver supply.

## Where the Allocation Strategy Works and Where It Fails

Where it works:

- the ML forecast allocation improves on the strongest baseline on both
  validation and test
- Manhattan contributes the largest absolute gain because it dominates total
  demand volume
- the strategy also trims idle driver rate while improving served demand, which
  means the gain is not coming from simply over-allocating more supply

Where it fails:

- early-morning hours such as `4 AM` and `5 AM` remain harder for allocation
- very sparse or shifting demand periods are harder to place well even with a
  stronger forecast
- the gain over last-week allocation is real, but not large enough to suggest
  that allocation is solved

## Business Interpretation

The business takeaway is that better demand forecasts can support better
proactive fleet positioning under constrained supply.

`historical_average_allocation_baseline` and `equal_allocation_baseline`
perform much worse because they do not adapt well to hourly and zone-level
demand changes. That is especially visible in a city like New York, where
demand concentration shifts sharply by hour and geography.

The ML-driven strategy adds value because it converts forecast structure into a
better supply-positioning decision. The gain is not dramatic, but because the
comparison benchmark is already strong, even a modest improvement can matter in
high-volume operations.

## Limitations of the Allocation Simulation

This phase can show whether better forecasts produce better allocation
recommendations under a fixed supply assumption.

This phase cannot claim:

- production-level dispatch accuracy
- true realized driver availability
- actual travel-time-aware repositioning quality
- actual driver acceptance behavior
- real dispatch policy performance under live city conditions

This remains a simulated decision layer using real demand and forecasted demand.
It should be interpreted as decision-support evidence, not as a production
dispatch engine.
