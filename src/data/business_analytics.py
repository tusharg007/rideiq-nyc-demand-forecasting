"""Business analytics and exploratory data analysis for RideIQ 2.0.

This phase focuses on business-question-driven exploration using a cleaned
analysis layer built from the January-March 2024 NYC TLC Yellow Taxi data.
"""

from __future__ import annotations

from html import escape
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
PROJECT_START = pd.Timestamp("2024-01-01")
PROJECT_END = pd.Timestamp("2024-04-01")
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["2024-01", "2024-02", "2024-03"]
AIRPORT_ZONE_PATTERNS = ["Airport", "LaGuardia", "JFK", "Newark", "EWR"]
ZONE_MIN_TRIPS_THRESHOLD = 1000
ROUTE_MIN_TRIPS_THRESHOLD = 100

ANALYSIS_COLUMNS = [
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


def _ensure_output_dirs() -> None:
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def _format_share(value: float) -> str:
    return f"{value * 100:.1f}%"


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f8f5ef" />'
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-family="Arial" '
        f'font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _save_vertical_bar_chart(
    data: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    output_path: Path,
    color: str,
    value_formatter=_format_share,
) -> None:
    width = 1050
    height = 620
    left_margin = 80
    right_margin = 40
    top_margin = 80
    bottom_margin = 125
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_value = float(data[value_col].max()) if not data.empty else 1.0
    max_value = max(max_value, 1e-9)
    bar_slot = chart_width / max(len(data), 1)
    bar_width = bar_slot * 0.62

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - (chart_height * tick / 5)
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{escape(value_formatter(tick_value))}</text>'
        )

    for index, row in enumerate(data.itertuples(index=False), start=0):
        x = left_margin + index * bar_slot + (bar_slot - bar_width) / 2
        value = float(getattr(row, value_col))
        bar_height = chart_height * (value / max_value)
        y = top_margin + chart_height - bar_height
        label = escape(str(getattr(row, label_col)))
        parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{color}" rx="3" />')
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{top_margin + chart_height + 20}" text-anchor="end" transform="rotate(35 {x + bar_width / 2} {top_margin + chart_height + 20})" font-family="Arial" font-size="11" fill="#1f2933">{label}</text>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{escape(value_formatter(value))}</text>'
        )

    _write_text(output_path, _svg_canvas(width, height, "".join(parts), title))


def _save_horizontal_bar_chart(
    data: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    output_path: Path,
    color: str,
    value_formatter=_format_share,
) -> None:
    width = 1200
    height = max(420, 80 + len(data) * 34)
    left_margin = 360
    right_margin = 100
    top_margin = 70
    bar_height = 20
    chart_width = width - left_margin - right_margin
    max_value = float(data[value_col].max()) if not data.empty else 1.0
    max_value = max(max_value, 1e-9)

    parts = []
    for index, row in enumerate(data.itertuples(index=False), start=0):
        y = top_margin + index * 30
        label = escape(str(getattr(row, label_col)))
        value = float(getattr(row, value_col))
        bar_width = chart_width * (value / max_value)
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 15}" text-anchor="end" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>'
            f'<rect x="{left_margin}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{color}" rx="3" />'
            f'<text x="{left_margin + bar_width + 8}" y="{y + 15}" font-family="Arial" font-size="12" fill="#1f2933">{escape(value_formatter(value))}</text>'
        )

    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        x = left_margin + chart_width * tick / 5
        parts.append(f'<line x1="{x}" y1="{top_margin - 12}" x2="{x}" y2="{height - 24}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{x}" y="{height - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#52606d">{escape(value_formatter(tick_value))}</text>'
        )

    _write_text(output_path, _svg_canvas(width, height, "".join(parts), title))


def _save_line_chart(
    chart_series: list[tuple[str, pd.DataFrame, str]],
    x_col: str,
    y_col: str,
    title: str,
    output_path: Path,
    x_labels: dict[int, str] | None = None,
    value_formatter=_format_share,
) -> None:
    width = 1100
    height = 620
    left_margin = 70
    right_margin = 40
    top_margin = 80
    bottom_margin = 90
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_x = max(int(series[x_col].max()) for _, series, _ in chart_series)
    min_x = min(int(series[x_col].min()) for _, series, _ in chart_series)
    max_y = max(float(series[y_col].max()) for _, series, _ in chart_series)
    max_y = max(max_y, 1e-9)

    parts = []
    for tick in range(0, 6):
        tick_value = max_y * tick / 5
        y = top_margin + chart_height - (chart_height * tick / 5)
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{escape(value_formatter(tick_value))}</text>'
        )

    x_range = max(max_x - min_x, 1)
    for x_tick in range(min_x, max_x + 1):
        x = left_margin + chart_width * ((x_tick - min_x) / x_range)
        label = x_labels[x_tick] if x_labels else str(x_tick)
        parts.append(f'<line x1="{x}" y1="{top_margin}" x2="{x}" y2="{top_margin + chart_height}" stroke="#eef2f7" stroke-width="1" />')
        parts.append(
            f'<text x="{x}" y="{height - 20}" text-anchor="middle" font-family="Arial" font-size="11" fill="#52606d">{escape(label)}</text>'
        )

    legend_y = 52
    legend_x = left_margin
    for label, series, color in chart_series:
        points = []
        for row in series.itertuples(index=False):
            x_value = int(getattr(row, x_col))
            y_value = float(getattr(row, y_col))
            x = left_margin + chart_width * ((x_value - min_x) / x_range)
            y = top_margin + chart_height - chart_height * (y_value / max_y)
            points.append(f"{x},{y}")
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" />')
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(points)}" />')
        parts.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="14" height="14" fill="{color}" rx="2" />')
        parts.append(
            f'<text x="{legend_x + 22}" y="{legend_y + 2}" font-family="Arial" font-size="12" fill="#1f2933">{escape(label)}</text>'
        )
        legend_x += 220

    _write_text(output_path, _svg_canvas(width, height, "".join(parts), title))


def _value_as_int(value: float) -> str:
    return f"{int(round(value)):,}"


def _value_as_currency(value: float) -> str:
    return f"${value:,.0f}"


def _value_as_minutes(value: float) -> str:
    return f"{value:.1f} min"


def load_zone_lookup() -> tuple[pd.DataFrame, pd.DataFrame]:
    zones = load_taxi_zone_lookup()
    pickup_zones = zones.rename(
        columns={
            "LocationID": "PULocationID",
            "Borough": "pickup_borough",
            "Zone": "pickup_zone",
            "service_zone": "pickup_service_zone",
        }
    )[["PULocationID", "pickup_borough", "pickup_zone", "pickup_service_zone"]]
    dropoff_zones = zones.rename(
        columns={
            "LocationID": "DOLocationID",
            "Borough": "dropoff_borough",
            "Zone": "dropoff_zone",
            "service_zone": "dropoff_service_zone",
        }
    )[["DOLocationID", "dropoff_borough", "dropoff_zone", "dropoff_service_zone"]]
    return pickup_zones, dropoff_zones


def load_business_analysis_dataset() -> pd.DataFrame:
    """Load, clean, and enrich the business analysis dataset."""
    validate_raw_data_files()
    pickup_zones, dropoff_zones = load_zone_lookup()

    monthly_frames: list[pd.DataFrame] = []
    for month_key in MONTH_ORDER:
        df = load_yellow_taxi_month(month_key, columns=ANALYSIS_COLUMNS)
        df["row_hash"] = pd.util.hash_pandas_object(df[ANALYSIS_COLUMNS], index=False).astype("uint64")
        df = df.drop_duplicates(subset=["row_hash"]).reset_index(drop=True)
        df["source_month"] = month_key

        pickup_ts = _to_datetime(df[PICKUP_COL])
        dropoff_ts = _to_datetime(df[DROPOFF_COL])
        df["pickup_datetime_parsed"] = pickup_ts
        df["dropoff_datetime_parsed"] = dropoff_ts

        df["is_invalid_timestamp"] = pickup_ts.isna() | dropoff_ts.isna() | (dropoff_ts <= pickup_ts)
        df["is_outside_project_period"] = (
            pickup_ts.isna()
            | dropoff_ts.isna()
            | (pickup_ts < PROJECT_START)
            | (pickup_ts >= PROJECT_END)
            | (dropoff_ts < PROJECT_START)
            | (dropoff_ts >= PROJECT_END)
        )

        df = df.loc[~df["is_invalid_timestamp"] & ~df["is_outside_project_period"]].copy()
        df["trip_duration_minutes"] = (
            (df["dropoff_datetime_parsed"] - df["pickup_datetime_parsed"]).dt.total_seconds() / 60.0
        )
        df["pickup_hour"] = df["pickup_datetime_parsed"].dt.hour
        df["pickup_day_of_week"] = pd.Categorical(
            df["pickup_datetime_parsed"].dt.day_name(),
            categories=DAY_ORDER,
            ordered=True,
        )
        df["pickup_date"] = df["pickup_datetime_parsed"].dt.date
        df["is_weekend"] = df["pickup_datetime_parsed"].dt.dayofweek >= 5
        df["weekpart"] = df["is_weekend"].map({True: "Weekend", False: "Weekday"})
        df["pickup_month_label"] = df["source_month"].map(
            {"2024-01": "Jan 2024", "2024-02": "Feb 2024", "2024-03": "Mar 2024"}
        )
        df["pickup_month_number"] = df["pickup_datetime_parsed"].dt.month
        df["pickup_is_night"] = df["pickup_hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])
        df["has_positive_distance"] = df["trip_distance"].fillna(0) > 0
        df["has_positive_fare"] = df["fare_amount"].fillna(0) > 0
        df["has_positive_total_amount"] = df["total_amount"].fillna(0) > 0
        df["has_positive_duration"] = df["trip_duration_minutes"].fillna(0) > 0
        df["is_valid_revenue_kpi_trip"] = df["has_positive_fare"] & df["has_positive_total_amount"]
        df["is_valid_distance_duration_kpi_trip"] = df["has_positive_distance"] & df["has_positive_duration"]
        df = df.merge(pickup_zones, how="left", on="PULocationID")
        df = df.merge(dropoff_zones, how="left", on="DOLocationID")

        for column in [
            "pickup_borough",
            "pickup_zone",
            "pickup_service_zone",
            "dropoff_borough",
            "dropoff_zone",
            "dropoff_service_zone",
        ]:
            df[column] = df[column].fillna("Unknown")

        df["pickup_zone_label"] = df["pickup_zone"] + " (" + df["pickup_borough"] + ")"
        df["dropoff_zone_label"] = df["dropoff_zone"] + " (" + df["dropoff_borough"] + ")"
        df["route_label"] = df["pickup_zone_label"] + " -> " + df["dropoff_zone_label"]

        airport_pattern = "|".join(AIRPORT_ZONE_PATTERNS)
        df["is_airport_related_trip"] = (
            df["pickup_zone"].str.contains(airport_pattern, case=False, na=False)
            | df["dropoff_zone"].str.contains(airport_pattern, case=False, na=False)
            | df["pickup_borough"].eq("EWR")
            | df["dropoff_borough"].eq("EWR")
            | df["Airport_fee"].gt(0)
        )
        monthly_frames.append(df)

    cleaned = pd.concat(monthly_frames, ignore_index=True)
    cleaned = cleaned.drop_duplicates(subset=["row_hash"]).drop(columns=["row_hash"]).reset_index(drop=True)

    return cleaned


def iter_clean_business_months() -> tuple[list[pd.DataFrame], dict[str, int]]:
    """Load and clean each analysis month separately for incremental aggregation."""
    validate_raw_data_files()
    pickup_zones, dropoff_zones = load_zone_lookup()
    airport_pattern = "|".join(AIRPORT_ZONE_PATTERNS)

    monthly_frames: list[pd.DataFrame] = []
    context = {
        "analysis_trip_count": 0,
        "valid_revenue_kpi_trip_count": 0,
        "valid_distance_duration_kpi_trip_count": 0,
        "weekend_trip_count": 0,
    }

    for month_key in MONTH_ORDER:
        df = load_yellow_taxi_month(month_key, columns=ANALYSIS_COLUMNS)
        df["row_hash"] = pd.util.hash_pandas_object(df[ANALYSIS_COLUMNS], index=False).astype("uint64")
        df = df.drop_duplicates(subset=["row_hash"]).reset_index(drop=True)
        df["source_month"] = month_key

        pickup_ts = _to_datetime(df[PICKUP_COL])
        dropoff_ts = _to_datetime(df[DROPOFF_COL])
        df["pickup_datetime_parsed"] = pickup_ts
        df["dropoff_datetime_parsed"] = dropoff_ts

        df["is_invalid_timestamp"] = pickup_ts.isna() | dropoff_ts.isna() | (dropoff_ts <= pickup_ts)
        df["is_outside_project_period"] = (
            pickup_ts.isna()
            | dropoff_ts.isna()
            | (pickup_ts < PROJECT_START)
            | (pickup_ts >= PROJECT_END)
            | (dropoff_ts < PROJECT_START)
            | (dropoff_ts >= PROJECT_END)
        )
        df = df.loc[~df["is_invalid_timestamp"] & ~df["is_outside_project_period"]].copy()

        df["trip_duration_minutes"] = (
            (df["dropoff_datetime_parsed"] - df["pickup_datetime_parsed"]).dt.total_seconds() / 60.0
        )
        df["pickup_hour"] = df["pickup_datetime_parsed"].dt.hour
        df["pickup_day_of_week"] = pd.Categorical(
            df["pickup_datetime_parsed"].dt.day_name(),
            categories=DAY_ORDER,
            ordered=True,
        )
        df["pickup_date"] = df["pickup_datetime_parsed"].dt.date
        df["is_weekend"] = df["pickup_datetime_parsed"].dt.dayofweek >= 5
        df["weekpart"] = df["is_weekend"].map({True: "Weekend", False: "Weekday"})
        df["pickup_month_label"] = df["source_month"].map(
            {"2024-01": "Jan 2024", "2024-02": "Feb 2024", "2024-03": "Mar 2024"}
        )
        df["pickup_month_number"] = df["pickup_datetime_parsed"].dt.month
        df["pickup_is_night"] = df["pickup_hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])
        df["has_positive_distance"] = df["trip_distance"].fillna(0) > 0
        df["has_positive_fare"] = df["fare_amount"].fillna(0) > 0
        df["has_positive_total_amount"] = df["total_amount"].fillna(0) > 0
        df["has_positive_duration"] = df["trip_duration_minutes"].fillna(0) > 0
        df["is_valid_revenue_kpi_trip"] = df["has_positive_fare"] & df["has_positive_total_amount"]
        df["is_valid_distance_duration_kpi_trip"] = df["has_positive_distance"] & df["has_positive_duration"]

        df = df.merge(pickup_zones, how="left", on="PULocationID")
        df = df.merge(dropoff_zones, how="left", on="DOLocationID")
        for column in [
            "pickup_borough",
            "pickup_zone",
            "pickup_service_zone",
            "dropoff_borough",
            "dropoff_zone",
            "dropoff_service_zone",
        ]:
            df[column] = df[column].fillna("Unknown")

        df["pickup_zone_label"] = df["pickup_zone"] + " (" + df["pickup_borough"] + ")"
        df["dropoff_zone_label"] = df["dropoff_zone"] + " (" + df["dropoff_borough"] + ")"
        df["route_label"] = df["pickup_zone_label"] + " -> " + df["dropoff_zone_label"]
        df["is_airport_related_trip"] = (
            df["pickup_zone"].str.contains(airport_pattern, case=False, na=False)
            | df["dropoff_zone"].str.contains(airport_pattern, case=False, na=False)
            | df["pickup_borough"].eq("EWR")
            | df["dropoff_borough"].eq("EWR")
            | df["Airport_fee"].gt(0)
        )
        for column in [
            "source_month",
            "pickup_month_label",
            "pickup_borough",
            "pickup_zone",
            "dropoff_borough",
            "dropoff_zone",
            "weekpart",
            "pickup_zone_label",
            "dropoff_zone_label",
            "route_label",
        ]:
            df[column] = df[column].astype("category")

        context["analysis_trip_count"] += len(df)
        context["valid_revenue_kpi_trip_count"] += int(df["is_valid_revenue_kpi_trip"].sum())
        context["valid_distance_duration_kpi_trip_count"] += int(df["is_valid_distance_duration_kpi_trip"].sum())
        context["weekend_trip_count"] += int(df["is_weekend"].sum())
        monthly_frames.append(df)

    return monthly_frames, context


def _combine_count_tables(frames: list[pd.DataFrame], group_columns: list[str], count_column: str = "trip_count") -> pd.DataFrame:
    combined = pd.concat(frames, ignore_index=True)
    return (
        combined.groupby(group_columns, dropna=False)[count_column]
        .sum()
        .reset_index()
    )


def _combine_revenue_metric_tables(frames: list[pd.DataFrame], group_columns: list[str], count_name: str) -> pd.DataFrame:
    combined = pd.concat(frames, ignore_index=True)
    grouped = (
        combined.groupby(group_columns, dropna=False)
        .agg(
            **{
                count_name: ("metric_trip_count", "sum"),
                "total_revenue": ("total_revenue", "sum"),
                "total_fare_amount": ("total_fare_amount", "sum"),
            }
        )
        .reset_index()
    )
    grouped["average_fare"] = grouped["total_fare_amount"] / grouped[count_name]
    return grouped


def _combine_duration_metric_tables(frames: list[pd.DataFrame], group_columns: list[str], count_name: str) -> pd.DataFrame:
    combined = pd.concat(frames, ignore_index=True)
    grouped = (
        combined.groupby(group_columns, dropna=False)
        .agg(
            **{
                count_name: ("metric_trip_count", "sum"),
                "total_duration_minutes": ("total_duration_minutes", "sum"),
            }
        )
        .reset_index()
    )
    grouped["average_trip_duration_minutes"] = grouped["total_duration_minutes"] / grouped[count_name]
    return grouped


def build_tables_from_monthly_data(monthly_frames: list[pd.DataFrame], context: dict[str, int]) -> dict[str, pd.DataFrame]:
    demand_borough_parts = []
    demand_zone_parts = []
    demand_hour_parts = []
    demand_day_parts = []
    demand_month_parts = []
    weekpart_parts = []
    zone_daily_parts = []
    night_zone_parts = []
    airport_zone_parts = []
    revenue_borough_parts = []
    revenue_zone_parts = []
    revenue_hour_parts = []
    route_count_parts = []
    route_revenue_parts = []
    route_duration_parts = []

    for df in monthly_frames:
        demand_borough_parts.append(
            df.groupby("pickup_borough", dropna=False).size().rename("trip_count").reset_index()
        )
        demand_zone_parts.append(
            df.groupby(["pickup_borough", "pickup_zone"], dropna=False).size().rename("trip_count").reset_index()
        )
        demand_hour_parts.append(df.groupby("pickup_hour").size().rename("trip_count").reset_index())
        demand_day_parts.append(
            df.groupby("pickup_day_of_week", dropna=False).size().rename("trip_count").reset_index()
        )
        demand_month_parts.append(
            df.groupby(["source_month", "pickup_month_label"], dropna=False).size().rename("trip_count").reset_index()
        )
        weekpart_parts.append(df.groupby("weekpart", dropna=False).size().rename("trip_count").reset_index())
        zone_daily_parts.append(
            df.groupby(["pickup_borough", "pickup_zone", "pickup_date"], dropna=False).size().rename("daily_trip_count").reset_index()
        )
        night_zone_parts.append(
            df.assign(night_trip_count=df["pickup_is_night"].astype(int))
            .groupby(["pickup_borough", "pickup_zone"], dropna=False)[["night_trip_count"]]
            .sum()
            .reset_index()
            .merge(
                df.groupby(["pickup_borough", "pickup_zone"], dropna=False).size().rename("trip_count").reset_index(),
                on=["pickup_borough", "pickup_zone"],
                how="left",
            )
        )
        airport_zone_parts.append(
            df.assign(airport_related_trip_count=df["is_airport_related_trip"].astype(int))
            .groupby(["pickup_borough", "pickup_zone"], dropna=False)[["airport_related_trip_count"]]
            .sum()
            .reset_index()
            .merge(
                df.groupby(["pickup_borough", "pickup_zone"], dropna=False).size().rename("trip_count").reset_index(),
                on=["pickup_borough", "pickup_zone"],
                how="left",
            )
        )

        revenue_df = df[df["is_valid_revenue_kpi_trip"]].copy()
        revenue_df["metric_trip_count"] = 1
        revenue_df["total_revenue"] = revenue_df["total_amount"]
        revenue_df["total_fare_amount"] = revenue_df["fare_amount"]
        revenue_borough_parts.append(
            revenue_df.groupby("pickup_borough", dropna=False)[["metric_trip_count", "total_revenue", "total_fare_amount"]]
            .sum()
            .reset_index()
        )
        revenue_zone_parts.append(
            revenue_df.groupby(["pickup_borough", "pickup_zone"], dropna=False)[["metric_trip_count", "total_revenue", "total_fare_amount"]]
            .sum()
            .reset_index()
        )
        revenue_hour_parts.append(
            revenue_df.groupby("pickup_hour")[["metric_trip_count", "total_revenue", "total_fare_amount"]]
            .sum()
            .reset_index()
        )
        route_revenue_parts.append(
            revenue_df.groupby(
                ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
                dropna=False,
            )[["metric_trip_count", "total_revenue", "total_fare_amount"]]
            .sum()
            .reset_index()
        )

        route_count_parts.append(
            df.groupby(
                ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
                dropna=False,
            )
            .size()
            .rename("trip_count")
            .reset_index()
        )

        duration_df = df[df["is_valid_distance_duration_kpi_trip"]].copy()
        duration_df["metric_trip_count"] = 1
        duration_df["total_duration_minutes"] = duration_df["trip_duration_minutes"]
        route_duration_parts.append(
            duration_df.groupby(
                ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
                dropna=False,
            )[["metric_trip_count", "total_duration_minutes"]]
            .sum()
            .reset_index()
        )

    demand_by_borough = _combine_count_tables(demand_borough_parts, ["pickup_borough"]).sort_values("trip_count", ascending=False).reset_index(drop=True)
    demand_by_borough = _add_share(demand_by_borough, "trip_count")

    demand_by_zone = _combine_count_tables(demand_zone_parts, ["pickup_borough", "pickup_zone"]).sort_values("trip_count", ascending=False).reset_index(drop=True)
    demand_by_zone["pickup_zone_label"] = (
        demand_by_zone["pickup_zone"].astype(str) + " (" + demand_by_zone["pickup_borough"].astype(str) + ")"
    )
    demand_by_zone = _add_share(demand_by_zone, "trip_count")

    demand_by_hour = _combine_count_tables(demand_hour_parts, ["pickup_hour"]).sort_values("pickup_hour").reset_index(drop=True)
    demand_by_day_of_week = _combine_count_tables(demand_day_parts, ["pickup_day_of_week"]).sort_values("pickup_day_of_week").reset_index(drop=True)
    demand_by_day_of_week = _add_share(demand_by_day_of_week, "trip_count")
    demand_by_month = _combine_count_tables(demand_month_parts, ["source_month", "pickup_month_label"]).sort_values("source_month").reset_index(drop=True)
    demand_by_month = _add_share(demand_by_month, "trip_count")
    weekday_vs_weekend_demand = _combine_count_tables(weekpart_parts, ["weekpart"]).sort_values("trip_count", ascending=False).reset_index(drop=True)
    weekday_vs_weekend_demand = _add_share(weekday_vs_weekend_demand, "trip_count")

    zone_daily = pd.concat(zone_daily_parts, ignore_index=True)
    zone_demand_variability = (
        zone_daily.groupby(["pickup_borough", "pickup_zone"], dropna=False)["daily_trip_count"]
        .agg(zone_trip_count="sum", active_days="count", mean_daily_trips="mean", std_daily_trips="std")
        .reset_index()
    )
    zone_demand_variability["std_daily_trips"] = zone_demand_variability["std_daily_trips"].fillna(0)
    zone_demand_variability["coefficient_of_variation"] = (
        zone_demand_variability["std_daily_trips"] / zone_demand_variability["mean_daily_trips"].replace(0, pd.NA)
    ).fillna(0)
    zone_demand_variability["pickup_zone_label"] = (
        zone_demand_variability["pickup_zone"].astype(str)
        + " ("
        + zone_demand_variability["pickup_borough"].astype(str)
        + ")"
    )
    zone_demand_variability = zone_demand_variability.sort_values(
        ["zone_trip_count", "coefficient_of_variation"], ascending=[False, False]
    ).reset_index(drop=True)

    night_demand_by_zone = _combine_count_tables(night_zone_parts, ["pickup_borough", "pickup_zone", "trip_count"], count_column="night_trip_count")
    night_demand_by_zone["night_trip_share"] = night_demand_by_zone["night_trip_count"] / night_demand_by_zone["trip_count"]
    night_demand_by_zone["pickup_zone_label"] = (
        night_demand_by_zone["pickup_zone"].astype(str) + " (" + night_demand_by_zone["pickup_borough"].astype(str) + ")"
    )
    night_demand_by_zone = night_demand_by_zone.sort_values(["trip_count", "night_trip_share"], ascending=[False, False]).reset_index(drop=True)

    airport_related_demand_by_zone = _combine_count_tables(
        airport_zone_parts, ["pickup_borough", "pickup_zone", "trip_count"], count_column="airport_related_trip_count"
    )
    airport_related_demand_by_zone["airport_related_share"] = (
        airport_related_demand_by_zone["airport_related_trip_count"] / airport_related_demand_by_zone["trip_count"]
    )
    airport_related_demand_by_zone["pickup_zone_label"] = (
        airport_related_demand_by_zone["pickup_zone"].astype(str)
        + " ("
        + airport_related_demand_by_zone["pickup_borough"].astype(str)
        + ")"
    )
    airport_related_demand_by_zone = airport_related_demand_by_zone.sort_values(
        ["airport_related_trip_count", "airport_related_share"], ascending=[False, False]
    ).reset_index(drop=True)

    revenue_by_borough = _combine_revenue_metric_tables(revenue_borough_parts, ["pickup_borough"], "revenue_trip_count")
    revenue_by_borough = revenue_by_borough.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    revenue_by_borough["revenue_share"] = revenue_by_borough["total_revenue"] / revenue_by_borough["total_revenue"].sum()
    revenue_by_borough = revenue_by_borough.drop(columns=["total_fare_amount"])

    revenue_by_zone = _combine_revenue_metric_tables(revenue_zone_parts, ["pickup_borough", "pickup_zone"], "revenue_trip_count")
    revenue_by_zone = revenue_by_zone.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    revenue_by_zone["pickup_zone_label"] = (
        revenue_by_zone["pickup_zone"].astype(str) + " (" + revenue_by_zone["pickup_borough"].astype(str) + ")"
    )
    revenue_by_zone["revenue_share"] = revenue_by_zone["total_revenue"] / revenue_by_zone["total_revenue"].sum()
    revenue_by_zone = revenue_by_zone.drop(columns=["total_fare_amount"])

    revenue_by_hour = _combine_revenue_metric_tables(revenue_hour_parts, ["pickup_hour"], "revenue_trip_count")
    revenue_by_hour = revenue_by_hour.sort_values("pickup_hour").reset_index(drop=True)
    revenue_by_hour = revenue_by_hour.drop(columns=["total_fare_amount"])

    top_routes_by_trip_count = _combine_count_tables(
        route_count_parts,
        ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
    ).sort_values("trip_count", ascending=False).reset_index(drop=True)

    top_routes_by_revenue = _combine_revenue_metric_tables(
        route_revenue_parts,
        ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
        "revenue_trip_count",
    ).sort_values("total_revenue", ascending=False).reset_index(drop=True)
    top_routes_by_revenue = top_routes_by_revenue.drop(columns=["total_fare_amount"])

    top_routes_by_average_fare = top_routes_by_revenue[top_routes_by_revenue["revenue_trip_count"] >= ROUTE_MIN_TRIPS_THRESHOLD].copy()
    top_routes_by_average_fare = top_routes_by_average_fare.sort_values("average_fare", ascending=False).reset_index(drop=True)

    top_routes_by_average_duration = _combine_duration_metric_tables(
        route_duration_parts,
        ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
        "route_trip_count",
    )
    top_routes_by_average_duration = top_routes_by_average_duration[
        top_routes_by_average_duration["route_trip_count"] >= ROUTE_MIN_TRIPS_THRESHOLD
    ].sort_values("average_trip_duration_minutes", ascending=False).reset_index(drop=True)
    top_routes_by_average_duration = top_routes_by_average_duration.drop(columns=["total_duration_minutes"])

    context["weekend_trip_share"] = context["weekend_trip_count"] / context["analysis_trip_count"] if context["analysis_trip_count"] else 0.0

    business_analytics_summary = build_business_analytics_summary_from_tables(
        context=context,
        demand_by_borough=demand_by_borough,
        demand_by_hour=demand_by_hour,
        demand_by_month=demand_by_month,
        revenue_by_borough=revenue_by_borough,
        top_routes_by_trip_count=top_routes_by_trip_count,
        zone_variability=zone_demand_variability,
    )

    return {
        "business_analytics_summary.csv": business_analytics_summary,
        "demand_by_borough.csv": demand_by_borough,
        "demand_by_zone.csv": demand_by_zone,
        "demand_by_hour.csv": demand_by_hour,
        "demand_by_day_of_week.csv": demand_by_day_of_week,
        "demand_by_month.csv": demand_by_month,
        "weekday_vs_weekend_demand.csv": weekday_vs_weekend_demand,
        "zone_demand_variability.csv": zone_demand_variability,
        "night_demand_by_zone.csv": night_demand_by_zone,
        "airport_related_demand_by_zone.csv": airport_related_demand_by_zone,
        "revenue_by_borough.csv": revenue_by_borough,
        "revenue_by_zone.csv": revenue_by_zone,
        "revenue_by_hour.csv": revenue_by_hour,
        "top_routes_by_trip_count.csv": top_routes_by_trip_count,
        "top_routes_by_revenue.csv": top_routes_by_revenue,
        "top_routes_by_average_fare.csv": top_routes_by_average_fare,
        "top_routes_by_average_duration.csv": top_routes_by_average_duration,
    }


def _add_share(df: pd.DataFrame, count_col: str) -> pd.DataFrame:
    output = df.copy()
    total = output[count_col].sum()
    output["share_of_trips"] = output[count_col] / total if total else 0.0
    return output


def summarize_demand_by_borough(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("pickup_borough", dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("trip_count", ascending=False)
        .reset_index(drop=True)
    )
    return _add_share(summary, "trip_count")


def summarize_demand_by_zone(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["pickup_borough", "pickup_zone"], dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("trip_count", ascending=False)
        .reset_index(drop=True)
    )
    summary["pickup_zone_label"] = summary["pickup_zone"] + " (" + summary["pickup_borough"] + ")"
    return _add_share(summary, "trip_count")


def summarize_demand_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("pickup_hour")
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("pickup_hour")
        .reset_index(drop=True)
    )


def summarize_demand_by_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("pickup_day_of_week", dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("pickup_day_of_week")
        .reset_index(drop=True)
    )
    return _add_share(summary, "trip_count")


def summarize_weekpart_demand(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("weekpart", dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("trip_count", ascending=False)
        .reset_index(drop=True)
    )
    return _add_share(summary, "trip_count")


def summarize_demand_by_month(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["source_month", "pickup_month_label"], dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("source_month")
        .reset_index(drop=True)
    )
    return _add_share(summary, "trip_count")


def summarize_zone_variability(df: pd.DataFrame) -> pd.DataFrame:
    zone_daily = (
        df.groupby(["pickup_borough", "pickup_zone", "pickup_date"], dropna=False)
        .size()
        .rename("daily_trip_count")
        .reset_index()
    )
    variability = (
        zone_daily.groupby(["pickup_borough", "pickup_zone"], dropna=False)["daily_trip_count"]
        .agg(zone_trip_count="sum", active_days="count", mean_daily_trips="mean", std_daily_trips="std")
        .reset_index()
    )
    variability["std_daily_trips"] = variability["std_daily_trips"].fillna(0)
    variability["coefficient_of_variation"] = variability["std_daily_trips"] / variability["mean_daily_trips"].replace(0, pd.NA)
    variability["coefficient_of_variation"] = variability["coefficient_of_variation"].fillna(0)
    variability["pickup_zone_label"] = variability["pickup_zone"] + " (" + variability["pickup_borough"] + ")"
    return variability.sort_values(["zone_trip_count", "coefficient_of_variation"], ascending=[False, False]).reset_index(drop=True)


def summarize_night_demand_by_zone(df: pd.DataFrame) -> pd.DataFrame:
    zone_counts = (
        df.groupby(["pickup_borough", "pickup_zone"], dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
    )
    night_counts = (
        df[df["pickup_is_night"]]
        .groupby(["pickup_borough", "pickup_zone"], dropna=False)
        .size()
        .rename("night_trip_count")
        .reset_index()
    )
    output = zone_counts.merge(night_counts, on=["pickup_borough", "pickup_zone"], how="left").fillna({"night_trip_count": 0})
    output["night_trip_count"] = output["night_trip_count"].astype(int)
    output["night_trip_share"] = output["night_trip_count"] / output["trip_count"]
    output["pickup_zone_label"] = output["pickup_zone"] + " (" + output["pickup_borough"] + ")"
    return output.sort_values(["trip_count", "night_trip_share"], ascending=[False, False]).reset_index(drop=True)


def summarize_airport_related_zones(df: pd.DataFrame) -> pd.DataFrame:
    zone_counts = (
        df.groupby(["pickup_borough", "pickup_zone"], dropna=False)
        .size()
        .rename("trip_count")
        .reset_index()
    )
    airport_counts = (
        df[df["is_airport_related_trip"]]
        .groupby(["pickup_borough", "pickup_zone"], dropna=False)
        .size()
        .rename("airport_related_trip_count")
        .reset_index()
    )
    output = zone_counts.merge(airport_counts, on=["pickup_borough", "pickup_zone"], how="left").fillna({"airport_related_trip_count": 0})
    output["airport_related_trip_count"] = output["airport_related_trip_count"].astype(int)
    output["airport_related_share"] = output["airport_related_trip_count"] / output["trip_count"]
    output["pickup_zone_label"] = output["pickup_zone"] + " (" + output["pickup_borough"] + ")"
    return output.sort_values(["airport_related_trip_count", "airport_related_share"], ascending=[False, False]).reset_index(drop=True)


def summarize_top_routes_by_trip_count(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(
            ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
            dropna=False,
        )
        .size()
        .rename("trip_count")
        .reset_index()
        .sort_values("trip_count", ascending=False)
        .reset_index(drop=True)
    )


def summarize_top_routes_by_revenue(df: pd.DataFrame) -> pd.DataFrame:
    revenue_trips = df[df["is_valid_revenue_kpi_trip"]].copy()
    return (
        revenue_trips.groupby(
            ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
            dropna=False,
        )
        .agg(revenue_trip_count=("total_amount", "size"), total_revenue=("total_amount", "sum"), average_fare=("fare_amount", "mean"))
        .reset_index()
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )


def summarize_top_routes_by_average_fare(df: pd.DataFrame) -> pd.DataFrame:
    revenue_trips = df[df["is_valid_revenue_kpi_trip"]].copy()
    summary = (
        revenue_trips.groupby(
            ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
            dropna=False,
        )
        .agg(route_trip_count=("fare_amount", "size"), average_fare=("fare_amount", "mean"), total_revenue=("total_amount", "sum"))
        .reset_index()
    )
    summary = summary[summary["route_trip_count"] >= ROUTE_MIN_TRIPS_THRESHOLD]
    return summary.sort_values("average_fare", ascending=False).reset_index(drop=True)


def summarize_top_routes_by_average_duration(df: pd.DataFrame) -> pd.DataFrame:
    duration_trips = df[df["is_valid_distance_duration_kpi_trip"]].copy()
    summary = (
        duration_trips.groupby(
            ["pickup_borough", "pickup_zone", "dropoff_borough", "dropoff_zone", "route_label"],
            dropna=False,
        )
        .agg(route_trip_count=("trip_duration_minutes", "size"), average_trip_duration_minutes=("trip_duration_minutes", "mean"))
        .reset_index()
    )
    summary = summary[summary["route_trip_count"] >= ROUTE_MIN_TRIPS_THRESHOLD]
    return summary.sort_values("average_trip_duration_minutes", ascending=False).reset_index(drop=True)


def summarize_revenue_by_borough(df: pd.DataFrame) -> pd.DataFrame:
    revenue_trips = df[df["is_valid_revenue_kpi_trip"]].copy()
    summary = (
        revenue_trips.groupby("pickup_borough", dropna=False)
        .agg(revenue_trip_count=("total_amount", "size"), total_revenue=("total_amount", "sum"), average_fare=("fare_amount", "mean"))
        .reset_index()
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    summary["revenue_share"] = summary["total_revenue"] / summary["total_revenue"].sum()
    return summary


def summarize_revenue_by_zone(df: pd.DataFrame) -> pd.DataFrame:
    revenue_trips = df[df["is_valid_revenue_kpi_trip"]].copy()
    summary = (
        revenue_trips.groupby(["pickup_borough", "pickup_zone"], dropna=False)
        .agg(revenue_trip_count=("total_amount", "size"), total_revenue=("total_amount", "sum"), average_fare=("fare_amount", "mean"))
        .reset_index()
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    summary["pickup_zone_label"] = summary["pickup_zone"] + " (" + summary["pickup_borough"] + ")"
    summary["revenue_share"] = summary["total_revenue"] / summary["total_revenue"].sum()
    return summary


def summarize_revenue_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    revenue_trips = df[df["is_valid_revenue_kpi_trip"]].copy()
    return (
        revenue_trips.groupby("pickup_hour")
        .agg(revenue_trip_count=("total_amount", "size"), total_revenue=("total_amount", "sum"), average_fare=("fare_amount", "mean"))
        .reset_index()
        .sort_values("pickup_hour")
        .reset_index(drop=True)
    )


def build_business_analytics_summary(
    cleaned_df: pd.DataFrame,
    demand_by_borough: pd.DataFrame,
    demand_by_hour: pd.DataFrame,
    demand_by_month: pd.DataFrame,
    revenue_by_borough: pd.DataFrame,
    top_routes_by_trip_count: pd.DataFrame,
    zone_variability: pd.DataFrame,
) -> pd.DataFrame:
    weekend_share = float(cleaned_df["is_weekend"].mean())
    peak_hour_row = demand_by_hour.sort_values("trip_count", ascending=False).iloc[0]
    peak_borough_row = demand_by_borough.iloc[0]
    peak_revenue_borough_row = revenue_by_borough.iloc[0]
    top_route_row = top_routes_by_trip_count.iloc[0]
    variability_focus = zone_variability[zone_variability["zone_trip_count"] >= ZONE_MIN_TRIPS_THRESHOLD].sort_values(
        "coefficient_of_variation", ascending=False
    )
    variability_row = variability_focus.iloc[0]

    rows = [
        {"metric_group": "dataset", "metric_name": "analysis_trip_count", "metric_value": len(cleaned_df), "metric_note": "After duplicate removal and timestamp/project-period filtering."},
        {"metric_group": "dataset", "metric_name": "valid_revenue_kpi_trip_count", "metric_value": int(cleaned_df["is_valid_revenue_kpi_trip"].sum()), "metric_note": "Trips used for revenue and average fare KPIs."},
        {"metric_group": "dataset", "metric_name": "valid_distance_duration_kpi_trip_count", "metric_value": int(cleaned_df["is_valid_distance_duration_kpi_trip"].sum()), "metric_note": "Trips used for distance and duration KPIs."},
        {"metric_group": "demand", "metric_name": "top_pickup_borough", "metric_value": peak_borough_row["pickup_borough"], "metric_note": f"Trip share: {peak_borough_row['share_of_trips']:.2%}"},
        {"metric_group": "demand", "metric_name": "peak_pickup_hour", "metric_value": int(peak_hour_row["pickup_hour"]), "metric_note": f"Trips: {int(peak_hour_row['trip_count']):,}"},
        {"metric_group": "demand", "metric_name": "weekend_trip_share", "metric_value": round(weekend_share, 6), "metric_note": "Share of cleaned trips starting on Saturday or Sunday."},
        {"metric_group": "demand", "metric_name": "largest_month", "metric_value": demand_by_month.sort_values("trip_count", ascending=False).iloc[0]["pickup_month_label"], "metric_note": "Month with the highest cleaned trip volume."},
        {"metric_group": "routes", "metric_name": "top_route_by_trip_count", "metric_value": top_route_row["route_label"], "metric_note": f"Trip count: {int(top_route_row['trip_count']):,}"},
        {"metric_group": "revenue", "metric_name": "top_revenue_borough", "metric_value": peak_revenue_borough_row["pickup_borough"], "metric_note": f"Revenue share: {peak_revenue_borough_row['revenue_share']:.2%}"},
        {"metric_group": "forecasting", "metric_name": "most_variable_large_zone", "metric_value": variability_row["pickup_zone_label"], "metric_note": f"Coefficient of variation: {variability_row['coefficient_of_variation']:.2f}, trips: {int(variability_row['zone_trip_count']):,}"},
    ]

    return pd.DataFrame(rows)


def build_business_analytics_summary_from_tables(
    context: dict[str, int | float],
    demand_by_borough: pd.DataFrame,
    demand_by_hour: pd.DataFrame,
    demand_by_month: pd.DataFrame,
    revenue_by_borough: pd.DataFrame,
    top_routes_by_trip_count: pd.DataFrame,
    zone_variability: pd.DataFrame,
) -> pd.DataFrame:
    peak_hour_row = demand_by_hour.sort_values("trip_count", ascending=False).iloc[0]
    peak_borough_row = demand_by_borough.iloc[0]
    peak_revenue_borough_row = revenue_by_borough.iloc[0]
    top_route_row = top_routes_by_trip_count.iloc[0]
    variability_focus = zone_variability[zone_variability["zone_trip_count"] >= ZONE_MIN_TRIPS_THRESHOLD].sort_values(
        "coefficient_of_variation", ascending=False
    )
    variability_row = variability_focus.iloc[0]
    top_month_row = demand_by_month.sort_values("trip_count", ascending=False).iloc[0]

    rows = [
        {
            "metric_group": "dataset",
            "metric_name": "analysis_trip_count",
            "metric_value": int(context["analysis_trip_count"]),
            "metric_note": "After duplicate removal and timestamp/project-period filtering.",
        },
        {
            "metric_group": "dataset",
            "metric_name": "valid_revenue_kpi_trip_count",
            "metric_value": int(context["valid_revenue_kpi_trip_count"]),
            "metric_note": "Trips used for revenue and average fare KPIs.",
        },
        {
            "metric_group": "dataset",
            "metric_name": "valid_distance_duration_kpi_trip_count",
            "metric_value": int(context["valid_distance_duration_kpi_trip_count"]),
            "metric_note": "Trips used for distance and duration KPIs.",
        },
        {
            "metric_group": "demand",
            "metric_name": "top_pickup_borough",
            "metric_value": peak_borough_row["pickup_borough"],
            "metric_note": f"Trip share: {peak_borough_row['share_of_trips']:.2%}",
        },
        {
            "metric_group": "demand",
            "metric_name": "peak_pickup_hour",
            "metric_value": int(peak_hour_row["pickup_hour"]),
            "metric_note": f"Trips: {int(peak_hour_row['trip_count']):,}",
        },
        {
            "metric_group": "demand",
            "metric_name": "weekend_trip_share",
            "metric_value": round(float(context["weekend_trip_share"]), 6),
            "metric_note": "Share of cleaned trips starting on Saturday or Sunday.",
        },
        {
            "metric_group": "demand",
            "metric_name": "largest_month",
            "metric_value": top_month_row["pickup_month_label"],
            "metric_note": "Month with the highest cleaned trip volume.",
        },
        {
            "metric_group": "routes",
            "metric_name": "top_route_by_trip_count",
            "metric_value": top_route_row["route_label"],
            "metric_note": f"Trip count: {int(top_route_row['trip_count']):,}",
        },
        {
            "metric_group": "revenue",
            "metric_name": "top_revenue_borough",
            "metric_value": peak_revenue_borough_row["pickup_borough"],
            "metric_note": f"Revenue share: {peak_revenue_borough_row['revenue_share']:.2%}",
        },
        {
            "metric_group": "forecasting",
            "metric_name": "most_variable_large_zone",
            "metric_value": variability_row["pickup_zone_label"],
            "metric_note": f"Coefficient of variation: {variability_row['coefficient_of_variation']:.2f}, trips: {int(variability_row['zone_trip_count']):,}",
        },
    ]

    return pd.DataFrame(rows)


def save_summary_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    demand_by_borough = summarize_demand_by_borough(df)
    demand_by_zone = summarize_demand_by_zone(df)
    demand_by_hour = summarize_demand_by_hour(df)
    demand_by_day_of_week = summarize_demand_by_day_of_week(df)
    demand_by_month = summarize_demand_by_month(df)
    weekday_vs_weekend_demand = summarize_weekpart_demand(df)
    zone_demand_variability = summarize_zone_variability(df)
    night_demand_by_zone = summarize_night_demand_by_zone(df)
    airport_related_demand_by_zone = summarize_airport_related_zones(df)
    revenue_by_borough = summarize_revenue_by_borough(df)
    revenue_by_zone = summarize_revenue_by_zone(df)
    revenue_by_hour = summarize_revenue_by_hour(df)
    top_routes_by_trip_count = summarize_top_routes_by_trip_count(df)
    top_routes_by_revenue = summarize_top_routes_by_revenue(df)
    top_routes_by_average_fare = summarize_top_routes_by_average_fare(df)
    top_routes_by_average_duration = summarize_top_routes_by_average_duration(df)

    table_map = {
        "demand_by_borough.csv": demand_by_borough,
        "demand_by_zone.csv": demand_by_zone,
        "demand_by_hour.csv": demand_by_hour,
        "demand_by_day_of_week.csv": demand_by_day_of_week,
        "demand_by_month.csv": demand_by_month,
        "weekday_vs_weekend_demand.csv": weekday_vs_weekend_demand,
        "zone_demand_variability.csv": zone_demand_variability,
        "night_demand_by_zone.csv": night_demand_by_zone,
        "airport_related_demand_by_zone.csv": airport_related_demand_by_zone,
        "revenue_by_borough.csv": revenue_by_borough,
        "revenue_by_zone.csv": revenue_by_zone,
        "revenue_by_hour.csv": revenue_by_hour,
        "top_routes_by_trip_count.csv": top_routes_by_trip_count,
        "top_routes_by_revenue.csv": top_routes_by_revenue,
        "top_routes_by_average_fare.csv": top_routes_by_average_fare,
        "top_routes_by_average_duration.csv": top_routes_by_average_duration,
    }

    summary_table = build_business_analytics_summary(
        cleaned_df=df,
        demand_by_borough=demand_by_borough,
        demand_by_hour=demand_by_hour,
        demand_by_month=demand_by_month,
        revenue_by_borough=revenue_by_borough,
        top_routes_by_trip_count=top_routes_by_trip_count,
        zone_variability=zone_demand_variability,
    )
    table_map["business_analytics_summary.csv"] = summary_table

    for filename, table in table_map.items():
        table.to_csv(REPORTS_TABLES_DIR / filename, index=False)

    return table_map


def save_figures(table_map: dict[str, pd.DataFrame]) -> None:
    demand_by_borough = table_map["demand_by_borough.csv"]
    top_pickup_zones = table_map["demand_by_zone.csv"].head(15).sort_values("trip_count", ascending=True)
    demand_by_hour = table_map["demand_by_hour.csv"]
    demand_by_day = table_map["demand_by_day_of_week.csv"].copy()
    demand_by_day["day_index"] = range(len(demand_by_day))
    demand_by_month = table_map["demand_by_month.csv"]
    revenue_by_borough = table_map["revenue_by_borough.csv"]
    revenue_by_hour = table_map["revenue_by_hour.csv"]
    top_routes_by_trip_count = table_map["top_routes_by_trip_count.csv"].head(15).sort_values("trip_count", ascending=True)

    _save_vertical_bar_chart(
        demand_by_borough,
        label_col="pickup_borough",
        value_col="trip_count",
        title="Pickup Demand by Borough",
        output_path=REPORTS_FIGURES_DIR / "pickup_demand_by_borough.svg",
        color="#2f6690",
        value_formatter=_value_as_int,
    )
    _save_horizontal_bar_chart(
        top_pickup_zones.assign(zone_label=top_pickup_zones["pickup_zone_label"]),
        label_col="zone_label",
        value_col="trip_count",
        title="Top 15 Pickup Zones by Trip Count",
        output_path=REPORTS_FIGURES_DIR / "top_15_pickup_zones_by_trip_count.svg",
        color="#c96f37",
        value_formatter=_value_as_int,
    )
    _save_line_chart(
        chart_series=[("Trips", demand_by_hour, "#4a7c59")],
        x_col="pickup_hour",
        y_col="trip_count",
        title="Trips by Hour of Day",
        output_path=REPORTS_FIGURES_DIR / "demand_by_hour_of_day.svg",
        value_formatter=_value_as_int,
    )
    _save_line_chart(
        chart_series=[("Trips", demand_by_day, "#7a3e65")],
        x_col="day_index",
        y_col="trip_count",
        title="Trips by Day of Week",
        output_path=REPORTS_FIGURES_DIR / "demand_by_day_of_week.svg",
        x_labels={index: day for index, day in enumerate(demand_by_day["pickup_day_of_week"].astype(str))},
        value_formatter=_value_as_int,
    )
    _save_vertical_bar_chart(
        demand_by_month,
        label_col="pickup_month_label",
        value_col="trip_count",
        title="Month-wise Demand Comparison",
        output_path=REPORTS_FIGURES_DIR / "demand_by_month.svg",
        color="#bc6c25",
        value_formatter=_value_as_int,
    )
    _save_vertical_bar_chart(
        revenue_by_borough,
        label_col="pickup_borough",
        value_col="total_revenue",
        title="Revenue by Borough",
        output_path=REPORTS_FIGURES_DIR / "revenue_by_borough.svg",
        color="#355070",
        value_formatter=_value_as_currency,
    )
    _save_line_chart(
        chart_series=[("Revenue", revenue_by_hour, "#d1495b")],
        x_col="pickup_hour",
        y_col="total_revenue",
        title="Revenue by Hour of Day",
        output_path=REPORTS_FIGURES_DIR / "revenue_by_hour.svg",
        value_formatter=_value_as_currency,
    )
    _save_horizontal_bar_chart(
        top_routes_by_trip_count.assign(route_display=top_routes_by_trip_count["route_label"]),
        label_col="route_display",
        value_col="trip_count",
        title="Top Routes by Trip Count",
        output_path=REPORTS_FIGURES_DIR / "top_routes_by_trip_count.svg",
        color="#6c584c",
        value_formatter=_value_as_int,
    )


def run_business_analytics() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    _ensure_output_dirs()
    monthly_frames, context = iter_clean_business_months()
    table_map = build_tables_from_monthly_data(monthly_frames, context)
    for filename, table in table_map.items():
        table.to_csv(REPORTS_TABLES_DIR / filename, index=False)
    save_figures(table_map)
    return table_map["business_analytics_summary.csv"], table_map


def main() -> None:
    summary_df, table_map = run_business_analytics()
    summary = table_map["business_analytics_summary.csv"]

    print("Business analytics and EDA completed.")
    trip_count = int(summary.loc[summary["metric_name"] == "analysis_trip_count", "metric_value"].iloc[0])
    print(f"Trips in cleaned analysis dataset: {trip_count:,}")
    print(f"Summary tables saved to: {REPORTS_TABLES_DIR}")
    print(f"Figures saved to: {REPORTS_FIGURES_DIR}")
    print("\nBusiness analytics summary:")
    print(summary)


if __name__ == "__main__":
    main()
