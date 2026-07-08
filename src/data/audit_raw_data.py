"""Step 1 raw data audit for RideIQ 2.0.

This script checks the January-March 2024 NYC TLC Yellow Taxi raw files before
any cleaning, feature engineering, modeling, API work, or dashboard work begins.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from .load_data import (
        PROJECT_ROOT,
        YELLOW_TAXI_FILES,
        load_taxi_zone_lookup,
        load_yellow_taxi_month,
        validate_raw_data_files,
    )
except ImportError:
    from load_data import (
        PROJECT_ROOT,
        YELLOW_TAXI_FILES,
        load_taxi_zone_lookup,
        load_yellow_taxi_month,
        validate_raw_data_files,
    )


PICKUP_COL = "tpep_pickup_datetime"
DROPOFF_COL = "tpep_dropoff_datetime"
AUDIT_START = pd.Timestamp("2024-01-01")
AUDIT_END = pd.Timestamp("2024-04-01")
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
AUDIT_SUMMARY_FILE = REPORTS_TABLES_DIR / "raw_data_audit_summary.csv"


def _print_section(title: str) -> None:
    print(f"\n{'=' * 80}")
    print(title)
    print("=" * 80)


def _count_missing(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns:
        return len(df)
    return int(df[column].isna().sum())


def _count_non_positive(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns:
        return len(df)
    return int((df[column].isna() | (df[column] <= 0)).sum())


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def audit_yellow_taxi_month(month: str) -> dict[str, object]:
    """Audit one yellow taxi monthly dataframe and return summary metrics."""
    df = load_yellow_taxi_month(month)

    _print_section(f"Yellow Taxi Raw Data: {month}")
    print(f"File: {YELLOW_TAXI_FILES[month]}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")

    print("\nColumns:")
    print(list(df.columns))

    print("\nDtypes:")
    print(df.dtypes)

    missing_values = df.isna().sum().sort_values(ascending=False)
    print("\nMissing values:")
    print(missing_values[missing_values > 0])

    duplicate_rows = int(df.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_rows:,}")

    pickup_ts = _to_datetime(df[PICKUP_COL]) if PICKUP_COL in df.columns else pd.Series(pd.NaT, index=df.index)
    dropoff_ts = _to_datetime(df[DROPOFF_COL]) if DROPOFF_COL in df.columns else pd.Series(pd.NaT, index=df.index)

    invalid_timestamps = int((pickup_ts.isna() | dropoff_ts.isna() | (dropoff_ts <= pickup_ts)).sum())
    non_positive_distance = _count_non_positive(df, "trip_distance")
    non_positive_fare = _count_non_positive(df, "fare_amount")
    non_positive_total = _count_non_positive(df, "total_amount")
    invalid_passenger_count = _count_non_positive(df, "passenger_count")
    missing_pu_location = _count_missing(df, "PULocationID")
    missing_do_location = _count_missing(df, "DOLocationID")
    outside_audit_period = int(
        (
            pickup_ts.isna()
            | dropoff_ts.isna()
            | (pickup_ts < AUDIT_START)
            | (pickup_ts >= AUDIT_END)
            | (dropoff_ts < AUDIT_START)
            | (dropoff_ts >= AUDIT_END)
        ).sum()
    )

    print("\nRule checks:")
    print(f"Invalid pickup/dropoff timestamps: {invalid_timestamps:,}")
    print(f"trip_distance <= 0 or missing: {non_positive_distance:,}")
    print(f"fare_amount <= 0 or missing: {non_positive_fare:,}")
    print(f"total_amount <= 0 or missing: {non_positive_total:,}")
    print(f"passenger_count missing or <= 0: {invalid_passenger_count:,}")
    print(f"PULocationID missing: {missing_pu_location:,}")
    print(f"DOLocationID missing: {missing_do_location:,}")
    print(f"Trips outside Jan-Mar 2024: {outside_audit_period:,}")

    return {
        "dataset": f"yellow_tripdata_{month}",
        "source_file": YELLOW_TAXI_FILES[month].name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "invalid_pickup_dropoff_timestamps": invalid_timestamps,
        "trip_distance_missing_or_le_0": non_positive_distance,
        "fare_amount_missing_or_le_0": non_positive_fare,
        "total_amount_missing_or_le_0": non_positive_total,
        "passenger_count_missing_or_le_0": invalid_passenger_count,
        "pu_location_id_missing": missing_pu_location,
        "do_location_id_missing": missing_do_location,
        "trips_outside_jan_mar_2024": outside_audit_period,
        "pickup_min": pickup_ts.min(),
        "pickup_max": pickup_ts.max(),
        "dropoff_min": dropoff_ts.min(),
        "dropoff_max": dropoff_ts.max(),
    }


def inspect_taxi_zone_lookup() -> dict[str, object]:
    """Print basic checks for taxi_zone_lookup.csv and return summary metrics."""
    zones = load_taxi_zone_lookup()

    _print_section("Taxi Zone Lookup")
    print(f"Shape: {zones.shape[0]:,} rows x {zones.shape[1]:,} columns")
    print("\nColumns:")
    print(list(zones.columns))

    location_id_count = zones["LocationID"].nunique() if "LocationID" in zones.columns else 0
    print(f"\nUnique LocationID count: {location_id_count:,}")

    print("\nBorough distribution:")
    if "Borough" in zones.columns:
        print(zones["Borough"].value_counts(dropna=False))
    else:
        print("Column 'Borough' not found.")

    print("\nMissing values:")
    print(zones.isna().sum().sort_values(ascending=False))

    return {
        "rows": len(zones),
        "columns": len(zones.columns),
        "unique_location_ids": int(location_id_count),
        "missing_values_total": int(zones.isna().sum().sum()),
    }


def run_audit() -> tuple[pd.DataFrame, dict[str, object]]:
    """Run the complete Step 1 raw data audit and save the summary table."""
    validate_raw_data_files()
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    monthly_results = [audit_yellow_taxi_month(month) for month in YELLOW_TAXI_FILES]
    summary = pd.DataFrame(monthly_results)
    summary.to_csv(AUDIT_SUMMARY_FILE, index=False)

    zone_summary = inspect_taxi_zone_lookup()

    _print_section("Audit Summary Saved")
    print(summary)
    print(f"\nSaved audit summary to: {AUDIT_SUMMARY_FILE}")

    return summary, zone_summary


def main() -> None:
    run_audit()


if __name__ == "__main__":
    main()
