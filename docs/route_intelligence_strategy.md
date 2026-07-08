# Route Intelligence Strategy

RideIQ 2.0 Phase 8 adds a route intelligence layer based on pickup-dropoff zone
pairs and unsupervised clustering.

## Why This Phase Exists

Demand forecasting tells us when and where pickups are likely to happen. Route
intelligence adds a different lens: which zone-to-zone movements matter most,
which kinds of trips recur across the city, and which route categories look
operationally distinct.

## Route Definition

Each route is defined as:

- pickup zone -> dropoff zone

The analysis aggregates Jan-Mar 2024 TLC Yellow Taxi trips into route-level
metrics after cleaning invalid or non-usable rows for revenue, distance, and
duration analysis.

## Cleaning Policy

This phase:

- removes duplicate rows
- removes invalid timestamps
- removes trips outside Jan-Mar 2024
- excludes trips with non-positive distance, fare, total amount, or duration
  from route metric calculations
- keeps rows with missing `passenger_count` if they otherwise remain valid for
  route analysis
- joins pickup and dropoff zone metadata from the TLC lookup table

## Route Metric Sanity Filters

This phase applies stricter sanity filters before route aggregation so route
clustering is built from realistic completed trips rather than meter, GPS, or
payment artifacts.

Trip-level filters keep only trips where:

- `trip_distance > 0`
- `trip_distance <= 100`
- `fare_amount > 0`
- `total_amount > 0`
- `duration_minutes > 1`
- `duration_minutes <= 180`
- `trip_speed_mph >= 1`
- `trip_speed_mph <= 80`
- `trip_fare_per_mile >= 0.5`
- `trip_fare_per_mile <= 100`

After aggregation, route-level sanity filters keep only routes where:

- `avg_trip_distance <= 75`
- `avg_speed_mph <= 70`
- `fare_per_mile` is between `0.5` and `100`
- `avg_duration_minutes` is between `1` and `180`

These filters remove physically unrealistic meter, GPS, or payment artifacts.
The goal is not to hide anomalies. RideIQ already preserves suspicious records
separately in the operational anomaly analysis. Route clustering is a different
step and should use realistic completed trips only.

## Why Clustering Is Useful

Clustering is useful because route behavior is not uniform across the city.
Some routes are dense urban short-hop movements, some are airport-linked, and
some are slower or more variable.

Rather than hand-writing route categories in advance, clustering lets the data
suggest natural route groupings using observed trip behavior.

## Why the Minimum Trip Threshold Matters

Only routes with at least `100` trips during Jan-Mar 2024 are included in the
clustering step.

That threshold reduces noise from rare routes whose averages and variances are
too unstable to support a defensible cluster interpretation.

In this run:

- rows before route metric filters: about `9.55M`
- rows after route metric filters: about `9.16M`
- rows removed by route metric filters: about `394K`
- total routes before the clustering threshold: about `36.2K`
- routes removed due to unknown or non-geocoded zones: about `721`
- routes after the unknown-zone filter: about `35.5K`
- routes meeting the clustering threshold: about `4.5K`

## Unknown and Non-Geocoded Route Handling

Unknown routes are not deleted from raw data globally.

They are excluded only from route clustering when:

- `pickup_zone`, `dropoff_zone`, `pickup_borough`, or `dropoff_borough` is
  unknown, empty, or missing
- the pickup or dropoff `LocationID` corresponds to a non-geocoded taxi zone
  such as `Unknown`, `N/A`, or `Outside of NYC`

This exclusion is specific to route intelligence and geospatial clustering,
because those steps require interpretable pickup-dropoff geography.

Earlier audit and anomaly phases already preserve broader data-quality context.
The goal here is not to erase those records from the project. The goal is to
keep route clustering focused on geographic pairs that can support meaningful
interpretation.

## Clustering Features

The KMeans clustering step uses standardized route features:

- `trip_count`
- `avg_total_amount`
- `avg_trip_distance`
- `avg_duration_minutes`
- `duration_std_minutes`
- `avg_speed_mph`
- `fare_per_mile`
- `revenue_per_minute`
- `weekend_trip_share`
- `night_trip_share`
- `airport_route_flag`
- `same_borough_flag`

These features capture route scale, revenue profile, movement shape, timing
mix, and basic geography.

## Choice of k

Candidate `k` values from `3` to `8` were tested using silhouette score.

The best silhouette score was achieved at:

- `k = 3`

That makes `k = 3` the most defensible choice for this phase after unknown and
non-geocoded routes are removed from the clustering pool. It is also a
practical number for interpretation because it separates major route patterns
cleanly without preserving artifact-driven structure.

## What the Clusters Look Like

The resulting route groups are dominated by:

- downtown Manhattan urban connector routes
- airport-linked high-revenue routes
- ultra-short high-volume Manhattan local routes

The route cluster profiles should be interpreted as descriptive route behavior,
not as proof of causality.

## How to Talk About the Results Carefully

This phase supports language like:

- high-volume route
- high-revenue route
- airport-linked route
- long-distance route
- short urban route
- slow high-friction route
- high-variability route

This phase does not support claims like:

- underpriced route
- overpriced route
- true profitability optimization

## Limitations

Important limitations:

- TLC data does not include platform commission
- TLC data does not include driver payout
- TLC data does not include surge strategy
- TLC data does not include supply availability or rider wait time
- clusters describe observed route behavior; they do not prove causality
- fare-per-mile differences should be interpreted as route characteristics, not
  automatic evidence of unfair pricing
- even after stronger sanity filters, cluster boundaries are still shaped by
  the chosen features and KMeans assumptions rather than by a universal ground
  truth of route categories

## Business Interpretation

The business value of this phase is that it turns route-level complexity into a
small number of understandable route types.

That can support:

- operations discussions about where high-friction travel patterns concentrate
- driver-positioning discussions around airport-linked or recurring dense urban
  routes
- pricing conversations framed carefully around route characteristics rather
  than unsupported profitability claims

The point is not to declare a route strategy complete. The point is to build a
defensible route intelligence layer that complements forecasting and allocation.
