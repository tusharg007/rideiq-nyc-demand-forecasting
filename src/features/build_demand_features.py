"""Build a leakage-safe hourly zone-level demand feature table for RideIQ 2.0."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd

try:
    from ..data.load_data import PROJECT_ROOT, load_taxi_zone_lookup, load_yellow_taxi_month, validate_raw_data_files
except ImportError:
    PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT_FALLBACK) not in sys.path:
        sys.path.append(str(PROJECT_ROOT_FALLBACK))
    from src.data.load_data import PROJECT_ROOT, load_taxi_zone_lookup, load_yellow_taxi_month, validate_raw_data_files


PICKUP_COL = "tpep_pickup_datetime"
DROPOFF_COL = "tpep_dropoff_datetime"
PROJECT_START = pd.Timestamp("2024-01-01 00:00:00")
PROJECT_END = pd.Timestamp("2024-04-01 00:00:00")
PROCESSED_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "hourly_zone_demand_features.parquet"
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "feature_engineering"
QUALITY_SUMMARY_FILE = REPORTS_TABLES_DIR / "demand_feature_summary.csv"

RAW_COLUMNS = [
    "VendorID",
    PICKUP_COL,
    DROPOFF_COL,
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "total_amount",
    "Airport_fee",
]

LAG_FEATURES = [1, 2, 3, 24, 168]
ROLLING_MEAN_WINDOWS = [3, 6, 12, 24, 168]
ROLLING_STD_WINDOWS = [24, 168]


def _ensure_output_dirs() -> None:
    PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def load_pickup_zone_lookup() -> pd.DataFrame:
    zones = load_taxi_zone_lookup().rename(
        columns={
            "LocationID": "PULocationID",
            "Borough": "pickup_borough",
            "Zone": "pickup_zone",
            "service_zone": "service_zone",
        }
    )
    zones = zones[["PULocationID", "pickup_borough", "pickup_zone", "service_zone"]].copy()
    zones["pickup_borough"] = zones["pickup_borough"].fillna("Unknown")
    zones["pickup_zone"] = zones["pickup_zone"].fillna("Unknown")
    zones["service_zone"] = zones["service_zone"].fillna("Unknown")
    return zones.sort_values("PULocationID").reset_index(drop=True)


def build_observed_hourly_pickups() -> pd.DataFrame:
    """Aggregate valid pickup events to observed hourly zone counts."""
    validate_raw_data_files()
    monthly_counts: list[pd.DataFrame] = []

    for month_key in ["2024-01", "2024-02", "2024-03"]:
        df = load_yellow_taxi_month(month_key, columns=RAW_COLUMNS)
        df["row_hash"] = pd.util.hash_pandas_object(df[RAW_COLUMNS], index=False).astype("uint64")
        df = df.drop_duplicates(subset=["row_hash"]).reset_index(drop=True)

        pickup_ts = _to_datetime(df[PICKUP_COL])
        dropoff_ts = _to_datetime(df[DROPOFF_COL])
        valid_timestamp = ~(pickup_ts.isna() | dropoff_ts.isna() | (dropoff_ts <= pickup_ts))
        in_project_period = (
            (pickup_ts >= PROJECT_START)
            & (pickup_ts < PROJECT_END)
            & (dropoff_ts >= PROJECT_START)
            & (dropoff_ts < PROJECT_END)
        )
        valid_location = df["PULocationID"].notna()

        cleaned = df.loc[valid_timestamp & in_project_period & valid_location, ["PULocationID"]].copy()
        cleaned["datetime_hour"] = pickup_ts.loc[cleaned.index].dt.floor("h")

        counts = (
            cleaned.groupby(["datetime_hour", "PULocationID"], dropna=False)
            .size()
            .rename("pickup_count")
            .reset_index()
        )
        monthly_counts.append(counts)

    observed = pd.concat(monthly_counts, ignore_index=True)
    observed = (
        observed.groupby(["datetime_hour", "PULocationID"], dropna=False)["pickup_count"]
        .sum()
        .reset_index()
        .sort_values(["PULocationID", "datetime_hour"])
        .reset_index(drop=True)
    )
    observed["PULocationID"] = observed["PULocationID"].astype(int)
    return observed


def build_complete_zone_hour_grid(zone_lookup: pd.DataFrame) -> pd.DataFrame:
    hours = pd.date_range(start=PROJECT_START, end=PROJECT_END, freq="h", inclusive="left")
    hour_frame = pd.DataFrame({"datetime_hour": hours})
    hour_frame["key"] = 1
    zone_frame = zone_lookup.copy()
    zone_frame["key"] = 1
    grid = hour_frame.merge(zone_frame, on="key", how="inner").drop(columns=["key"])
    return grid.sort_values(["PULocationID", "datetime_hour"]).reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["hour"] = output["datetime_hour"].dt.hour
    output["day_of_week"] = output["datetime_hour"].dt.dayofweek
    output["day_name"] = output["datetime_hour"].dt.day_name()
    output["is_weekend"] = output["day_of_week"] >= 5
    output["month"] = output["datetime_hour"].dt.month
    output["week_of_year"] = output["datetime_hour"].dt.isocalendar().week.astype(int)
    output["is_rush_hour"] = output["hour"].isin([7, 8, 9, 16, 17, 18, 19])
    output["is_night"] = output["hour"].isin([0, 1, 2, 3, 4, 5, 22, 23])
    output["is_business_hour"] = output["hour"].between(9, 17, inclusive="both")
    return output


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["hour_sin"] = np.sin(2 * np.pi * output["hour"] / 24.0)
    output["hour_cos"] = np.cos(2 * np.pi * output["hour"] / 24.0)
    output["day_of_week_sin"] = np.sin(2 * np.pi * output["day_of_week"] / 7.0)
    output["day_of_week_cos"] = np.cos(2 * np.pi * output["day_of_week"] / 7.0)
    return output


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.sort_values(["PULocationID", "datetime_hour"]).reset_index(drop=True).copy()
    grouped = output.groupby("PULocationID", sort=False)["pickup_count"]

    for lag in LAG_FEATURES:
        output[f"lag_{lag}h_pickup_count"] = grouped.shift(lag)

    shifted_counts = grouped.shift(1)
    zone_groups = output.groupby("PULocationID", sort=False)

    for window in ROLLING_MEAN_WINDOWS:
        output[f"rolling_{window}h_mean"] = (
            shifted_counts.groupby(output["PULocationID"], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    for window in ROLLING_STD_WINDOWS:
        output[f"rolling_{window}h_std"] = (
            shifted_counts.groupby(output["PULocationID"], sort=False)
            .rolling(window=window, min_periods=1)
            .std()
            .reset_index(level=0, drop=True)
        )

    del zone_groups
    return output


def add_demand_context_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    zone_stats = (
        output.groupby(["PULocationID", "pickup_borough"], dropna=False)["pickup_count"]
        .agg(
            zone_total_pickups_jan_mar="sum",
            zone_average_hourly_pickups="mean",
        )
        .reset_index()
    )
    zone_stats["zone_demand_rank"] = zone_stats["zone_total_pickups_jan_mar"].rank(method="dense", ascending=False).astype(int)

    borough_stats = (
        output.groupby("pickup_borough", dropna=False)["pickup_count"]
        .mean()
        .rename("borough_average_hourly_pickups")
        .reset_index()
    )

    output = output.merge(zone_stats, on=["PULocationID", "pickup_borough"], how="left")
    output = output.merge(borough_stats, on="pickup_borough", how="left")
    return output


def add_split_labels(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    validation_start = pd.Timestamp("2024-03-01 00:00:00")
    test_start = pd.Timestamp("2024-03-18 00:00:00")
    output["split"] = np.select(
        [
            output["datetime_hour"] < validation_start,
            output["datetime_hour"] < test_start,
        ],
        [
            "train",
            "validation",
        ],
        default="test",
    )
    return output


def build_feature_table() -> pd.DataFrame:
    zone_lookup = load_pickup_zone_lookup()
    observed = build_observed_hourly_pickups()
    grid = build_complete_zone_hour_grid(zone_lookup)
    features = grid.merge(observed, on=["datetime_hour", "PULocationID"], how="left")
    features["pickup_count"] = features["pickup_count"].fillna(0).astype(int)
    features = add_calendar_features(features)
    features = add_cyclical_features(features)
    features = add_lag_and_rolling_features(features)
    features = add_demand_context_features(features)
    features = add_split_labels(features)
    features = features.sort_values(["PULocationID", "datetime_hour"]).reset_index(drop=True)
    return features


def build_quality_summary(df: pd.DataFrame, zone_lookup: pd.DataFrame) -> pd.DataFrame:
    expected_hours = int((PROJECT_END - PROJECT_START) / pd.Timedelta(hours=1))
    expected_rows = expected_hours * zone_lookup["PULocationID"].nunique()
    duplicate_rows = int(df.duplicated(subset=["datetime_hour", "PULocationID"]).sum())
    zero_demand_rows = int((df["pickup_count"] == 0).sum())

    lag_checks = []
    for lag in LAG_FEATURES:
        feature_name = f"lag_{lag}h_pickup_count"
        unexpected_missing = int(
            df.groupby("PULocationID", sort=False)
            .apply(lambda group: group.iloc[lag:][feature_name].isna().sum(), include_groups=False)
            .sum()
        )
        lag_checks.append((feature_name, unexpected_missing))

    summary_rows = [
        {
            "check_name": "unique_zones",
            "value": int(df["PULocationID"].nunique()),
            "status": "pass" if df["PULocationID"].nunique() == zone_lookup["PULocationID"].nunique() else "fail",
            "detail": "Unique pickup zones represented in the feature table.",
        },
        {
            "check_name": "hourly_coverage_rows",
            "value": int(len(df)),
            "status": "pass" if len(df) == expected_rows else "fail",
            "detail": f"Expected complete zone-hour grid rows: {expected_rows}.",
        },
        {
            "check_name": "datetime_min",
            "value": df["datetime_hour"].min(),
            "status": "pass" if df["datetime_hour"].min() == PROJECT_START else "fail",
            "detail": "Earliest hourly timestamp in the feature table.",
        },
        {
            "check_name": "datetime_max",
            "value": df["datetime_hour"].max(),
            "status": "pass" if df["datetime_hour"].max() == PROJECT_END - pd.Timedelta(hours=1) else "fail",
            "detail": "Latest hourly timestamp in the feature table.",
        },
        {
            "check_name": "duplicate_zone_hour_rows",
            "value": duplicate_rows,
            "status": "pass" if duplicate_rows == 0 else "fail",
            "detail": "Duplicate rows at the zone-hour grain should not exist.",
        },
        {
            "check_name": "pickup_count_missing",
            "value": int(df["pickup_count"].isna().sum()),
            "status": "pass" if df["pickup_count"].isna().sum() == 0 else "fail",
            "detail": "Target column must never be missing.",
        },
        {
            "check_name": "zero_demand_rows",
            "value": zero_demand_rows,
            "status": "pass" if zero_demand_rows > 0 else "fail",
            "detail": "Zero-demand zone-hours should exist in the complete grid.",
        },
    ]

    for feature_name, unexpected_missing in lag_checks:
        summary_rows.append(
            {
                "check_name": f"{feature_name}_unexpected_missing",
                "value": unexpected_missing,
                "status": "pass" if unexpected_missing == 0 else "fail",
                "detail": "Missing lag values should only appear at the start of each zone time series.",
            }
        )

    split_counts = df.groupby("split").size().rename("row_count").reset_index()
    for row in split_counts.itertuples(index=False):
        summary_rows.append(
            {
                "check_name": f"split_{row.split}_rows",
                "value": int(row.row_count),
                "status": "info",
                "detail": "Number of feature rows assigned to this split.",
            }
        )

    return pd.DataFrame(summary_rows)


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f7f5ef" />'
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def save_example_zone_chart(df: pd.DataFrame) -> None:
    zone_totals = (
        df.groupby(["PULocationID", "pickup_zone"], dropna=False)["pickup_count"]
        .sum()
        .reset_index()
        .sort_values("pickup_count", ascending=False)
    )
    example_zone_id = int(zone_totals.iloc[0]["PULocationID"])
    chart_df = (
        df[df["PULocationID"] == example_zone_id]
        .sort_values("datetime_hour")
        .tail(72)
        .reset_index(drop=True)
    )

    width = 1200
    height = 650
    left_margin = 70
    right_margin = 40
    top_margin = 70
    bottom_margin = 90
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_value = float(
        chart_df[["pickup_count", "lag_24h_pickup_count", "rolling_24h_mean"]].max().max()
    )
    max_value = max(max_value, 1.0)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - (chart_height * tick / 5)
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{int(round(tick_value))}</text>'
        )

    def add_line(column: str, color: str, label: str, legend_x: int) -> None:
        points = []
        for idx, row in enumerate(chart_df.itertuples(index=False)):
            x = left_margin + chart_width * (idx / max(len(chart_df) - 1, 1))
            y_value = float(getattr(row, column)) if pd.notna(getattr(row, column)) else 0.0
            y = top_margin + chart_height - chart_height * (y_value / max_value)
            points.append(f"{x},{y}")
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(points)}" />')
        parts.append(f'<rect x="{legend_x}" y="46" width="14" height="14" fill="{color}" rx="2" />')
        parts.append(
            f'<text x="{legend_x + 22}" y="58" font-family="Arial" font-size="12" fill="#1f2933">{escape(label)}</text>'
        )

    add_line("pickup_count", "#2f6690", "pickup_count", 80)
    add_line("lag_24h_pickup_count", "#d1495b", "lag_24h_pickup_count", 260)
    add_line("rolling_24h_mean", "#4a7c59", "rolling_24h_mean", 490)

    for idx, row in enumerate(chart_df.itertuples(index=False)):
        x = left_margin + chart_width * (idx / max(len(chart_df) - 1, 1))
        if idx % 12 == 0 or idx == len(chart_df) - 1:
            label = pd.Timestamp(row.datetime_hour).strftime("%m-%d %H:%M")
            parts.append(
                f'<text x="{x}" y="{height - 18}" text-anchor="middle" font-family="Arial" font-size="10" fill="#52606d">{escape(label)}</text>'
            )

    chart_title = f"Example Zone Time Series: {zone_totals.iloc[0]['pickup_zone']} (PULocationID {example_zone_id})"
    svg = _svg_canvas(width, height, "".join(parts), chart_title)
    (REPORTS_FIGURES_DIR / "example_zone_lag_rolling_features.svg").write_text(svg, encoding="utf-8")


def run_feature_build() -> tuple[pd.DataFrame, pd.DataFrame]:
    _ensure_output_dirs()
    zone_lookup = load_pickup_zone_lookup()
    features = build_feature_table()
    quality_summary = build_quality_summary(features, zone_lookup)
    features.to_parquet(PROCESSED_DATA_FILE, index=False)
    quality_summary.to_csv(QUALITY_SUMMARY_FILE, index=False)
    save_example_zone_chart(features)
    return features, quality_summary


def main() -> None:
    features, quality_summary = run_feature_build()
    print("Demand feature engineering completed.")
    print(f"Feature table rows: {len(features):,}")
    print(f"Processed dataset saved to: {PROCESSED_DATA_FILE}")
    print(f"Quality summary saved to: {QUALITY_SUMMARY_FILE}")
    print("\nQuality summary:")
    print(quality_summary)


if __name__ == "__main__":
    main()
