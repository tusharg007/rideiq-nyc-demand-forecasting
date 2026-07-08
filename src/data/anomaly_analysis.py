"""Operational anomaly analysis for RideIQ 2.0.

This module preserves potentially informative anomalies instead of discarding
them blindly. It creates anomaly flags, joins pickup-zone metadata, aggregates
patterns across business dimensions, and saves reproducible tables and charts.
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

ANOMALY_FLAG_COLUMNS = [
    "is_zero_or_negative_distance",
    "is_zero_or_negative_fare",
    "is_zero_or_negative_total_amount",
    "is_invalid_timestamp",
    "is_outside_project_period",
    "is_missing_passenger_count",
]

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "Unknown",
]

PAYMENT_TYPE_LABELS = {
    0: "0 - Flex Fare / Unknown",
    1: "1 - Credit Card",
    2: "2 - Cash",
    3: "3 - No Charge",
    4: "4 - Dispute",
    5: "5 - Unknown",
    6: "6 - Voided Trip",
}


def _ensure_output_dirs() -> None:
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def _make_group_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    if len(columns) == 1:
        return frame[columns[0]].astype(str)
    return frame[columns].astype(str).agg(" | ".join, axis=1)


def _month_name_from_key(month_key: str) -> str:
    return pd.Period(month_key, freq="M").strftime("%b %Y")


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _format_rate(value: float) -> str:
    return f"{value * 100:.1f}%"


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f7f4ef" />'
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-family="Arial" '
        f'font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def _save_horizontal_bar_chart(
    data: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    output_path: Path,
) -> None:
    width = 1200
    height = max(420, 80 + len(data) * 34)
    left_margin = 340
    right_margin = 80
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
            f'<rect x="{left_margin}" y="{y}" width="{bar_width}" height="{bar_height}" fill="#c96f37" rx="3" />'
            f'<text x="{left_margin + bar_width + 8}" y="{y + 15}" font-family="Arial" font-size="12" fill="#1f2933">{_format_rate(value)}</text>'
        )

    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        x = left_margin + chart_width * tick / 5
        parts.append(f'<line x1="{x}" y1="{top_margin - 12}" x2="{x}" y2="{height - 24}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{x}" y="{height - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#52606d">{_format_rate(tick_value)}</text>'
        )

    _write_text(output_path, _svg_canvas(width, height, "".join(parts), title))


def _save_vertical_bar_chart(
    data: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    output_path: Path,
    color: str,
) -> None:
    width = 1000
    height = 600
    left_margin = 80
    right_margin = 40
    top_margin = 80
    bottom_margin = 120
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_value = float(data[value_col].max()) if not data.empty else 1.0
    max_value = max(max_value, 1e-9)
    bar_slot = chart_width / max(len(data), 1)
    bar_width = bar_slot * 0.65

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - (chart_height * tick / 5)
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{_format_rate(tick_value)}</text>'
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
            f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{_format_rate(value)}</text>'
        )

    _write_text(output_path, _svg_canvas(width, height, "".join(parts), title))


def _save_line_chart(
    chart_series: list[tuple[str, pd.DataFrame, str]],
    x_col: str,
    y_col: str,
    title: str,
    output_path: Path,
) -> None:
    width = 1100
    height = 620
    left_margin = 70
    right_margin = 40
    top_margin = 80
    bottom_margin = 80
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
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{_format_rate(tick_value)}</text>'
        )

    x_range = max(max_x - min_x, 1)
    for x_tick in range(min_x, max_x + 1):
        x = left_margin + chart_width * ((x_tick - min_x) / x_range)
        parts.append(f'<line x1="{x}" y1="{top_margin}" x2="{x}" y2="{top_margin + chart_height}" stroke="#eef2f7" stroke-width="1" />')
        parts.append(
            f'<text x="{x}" y="{height - 18}" text-anchor="middle" font-family="Arial" font-size="11" fill="#52606d">{x_tick}</text>'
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


def _save_grouped_bar_chart(
    data: pd.DataFrame,
    category_col: str,
    series_specs: list[tuple[str, str, str]],
    title: str,
    output_path: Path,
) -> None:
    width = 1000
    height = 600
    left_margin = 80
    right_margin = 40
    top_margin = 80
    bottom_margin = 110
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_value = max(float(data[col].max()) for _, col, _ in series_specs)
    max_value = max(max_value, 1e-9)
    category_slot = chart_width / max(len(data), 1)
    bar_width = (category_slot * 0.7) / max(len(series_specs), 1)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - (chart_height * tick / 5)
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{_format_rate(tick_value)}</text>'
        )

    for category_index, (_, row) in enumerate(data.iterrows(), start=0):
        category_x = left_margin + category_index * category_slot + category_slot * 0.15
        label = escape(str(row[category_col]))
        for series_index, (_, col, color) in enumerate(series_specs):
            value = float(row[col])
            bar_height = chart_height * (value / max_value)
            x = category_x + series_index * bar_width
            y = top_margin + chart_height - bar_height
            parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{color}" rx="3" />')
        parts.append(
            f'<text x="{category_x + (len(series_specs) * bar_width) / 2}" y="{top_margin + chart_height + 24}" text-anchor="middle" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>'
        )

    legend_x = left_margin
    for label, _, color in series_specs:
        parts.append(f'<rect x="{legend_x}" y="50" width="14" height="14" fill="{color}" rx="2" />')
        parts.append(
            f'<text x="{legend_x + 22}" y="62" font-family="Arial" font-size="12" fill="#1f2933">{escape(label)}</text>'
        )
        legend_x += 210

    _write_text(output_path, _svg_canvas(width, height, "".join(parts), title))


def load_flagged_anomaly_data() -> pd.DataFrame:
    """Load Jan-Mar 2024 raw data, create anomaly flags, and join pickup zones."""
    validate_raw_data_files()

    zones = load_taxi_zone_lookup().rename(
        columns={
            "LocationID": "PULocationID",
            "Borough": "pickup_borough",
            "Zone": "pickup_zone",
            "service_zone": "pickup_service_zone",
        }
    )
    zones = zones[["PULocationID", "pickup_borough", "pickup_zone", "pickup_service_zone"]].copy()

    monthly_frames: list[pd.DataFrame] = []
    for month_key in YELLOW_TAXI_FILES:
        df = load_yellow_taxi_month(month_key).copy()
        df["source_month"] = month_key

        pickup_ts = _to_datetime(df[PICKUP_COL])
        dropoff_ts = _to_datetime(df[DROPOFF_COL])

        df["pickup_datetime_parsed"] = pickup_ts
        df["dropoff_datetime_parsed"] = dropoff_ts

        df["is_zero_or_negative_distance"] = df["trip_distance"].isna() | (df["trip_distance"] <= 0)
        df["is_zero_or_negative_fare"] = df["fare_amount"].isna() | (df["fare_amount"] <= 0)
        df["is_zero_or_negative_total_amount"] = df["total_amount"].isna() | (df["total_amount"] <= 0)
        df["is_invalid_timestamp"] = pickup_ts.isna() | dropoff_ts.isna() | (dropoff_ts <= pickup_ts)
        df["is_outside_project_period"] = (
            pickup_ts.isna()
            | dropoff_ts.isna()
            | (pickup_ts < PROJECT_START)
            | (pickup_ts >= PROJECT_END)
            | (dropoff_ts < PROJECT_START)
            | (dropoff_ts >= PROJECT_END)
        )
        df["is_missing_passenger_count"] = df["passenger_count"].isna() | (df["passenger_count"] <= 0)
        df["is_any_operational_anomaly"] = df[ANOMALY_FLAG_COLUMNS].any(axis=1)

        df["pickup_hour_of_day"] = pickup_ts.dt.hour
        df["pickup_hour_of_day_label"] = pickup_ts.dt.hour.astype("Int64").astype(str).replace("<NA>", "Unknown")
        df["pickup_day_of_week"] = pickup_ts.dt.day_name().fillna("Unknown")
        df["pickup_day_of_week"] = pd.Categorical(df["pickup_day_of_week"], categories=DAY_ORDER, ordered=True)
        df = df.merge(zones, how="left", on="PULocationID")
        df["pickup_borough"] = df["pickup_borough"].fillna("Unknown")
        df["pickup_zone"] = df["pickup_zone"].fillna("Unknown")
        df["pickup_service_zone"] = df["pickup_service_zone"].fillna("Unknown")
        df["payment_type_label"] = df["payment_type"].map(PAYMENT_TYPE_LABELS).fillna(df["payment_type"].astype(str))

        monthly_frames.append(df)

    combined = pd.concat(monthly_frames, ignore_index=True)
    return combined


def build_overall_anomaly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return total counts and rates for each anomaly flag."""
    total_trips = len(df)
    rows = []

    for flag in ANOMALY_FLAG_COLUMNS + ["is_any_operational_anomaly"]:
        anomaly_count = int(df[flag].sum())
        rows.append(
            {
                "dimension": "overall",
                "group_value": "all_trips",
                "anomaly_type": flag,
                "total_trips": total_trips,
                "anomaly_count": anomaly_count,
                "anomaly_rate": anomaly_count / total_trips if total_trips else 0.0,
            }
        )

    return pd.DataFrame(rows)


def aggregate_anomaly_rates(
    df: pd.DataFrame,
    group_columns: list[str],
    dimension_name: str,
    sort_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate anomaly counts and rates by a business dimension."""
    grouped = df.groupby(group_columns, dropna=False)
    totals = grouped.size().rename("total_trips").reset_index()
    totals["dimension"] = dimension_name
    totals["group_value"] = _make_group_key(totals, group_columns)

    outputs = []
    for flag in ANOMALY_FLAG_COLUMNS + ["is_any_operational_anomaly"]:
        counts = grouped[flag].sum().rename("anomaly_count").reset_index()
        merged = totals.merge(counts, on=group_columns, how="left")
        merged["anomaly_type"] = flag
        merged["anomaly_rate"] = merged["anomaly_count"] / merged["total_trips"]
        outputs.append(merged)

    result = pd.concat(outputs, ignore_index=True)

    base_columns = group_columns + ["dimension", "group_value", "anomaly_type", "total_trips", "anomaly_count", "anomaly_rate"]
    result = result[base_columns]

    if sort_columns:
        result = result.sort_values(sort_columns).reset_index(drop=True)

    return result


def save_summary_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create and save anomaly summary tables to reports/tables."""
    table_map = {
        "anomaly_overall_summary.csv": build_overall_anomaly_summary(df),
        "anomaly_by_month.csv": aggregate_anomaly_rates(
            df,
            group_columns=["source_month"],
            dimension_name="month",
            sort_columns=["source_month", "anomaly_type"],
        ),
        "anomaly_by_hour_of_day.csv": aggregate_anomaly_rates(
            df,
            group_columns=["pickup_hour_of_day_label"],
            dimension_name="hour_of_day",
            sort_columns=["pickup_hour_of_day_label", "anomaly_type"],
        ),
        "anomaly_by_day_of_week.csv": aggregate_anomaly_rates(
            df,
            group_columns=["pickup_day_of_week"],
            dimension_name="day_of_week",
            sort_columns=["pickup_day_of_week", "anomaly_type"],
        ),
        "anomaly_by_pickup_borough.csv": aggregate_anomaly_rates(
            df,
            group_columns=["pickup_borough"],
            dimension_name="pickup_borough",
            sort_columns=["pickup_borough", "anomaly_type"],
        ),
        "anomaly_by_pickup_zone.csv": aggregate_anomaly_rates(
            df,
            group_columns=["pickup_borough", "pickup_zone"],
            dimension_name="pickup_zone",
            sort_columns=["pickup_borough", "pickup_zone", "anomaly_type"],
        ),
        "anomaly_by_vendor.csv": aggregate_anomaly_rates(
            df,
            group_columns=["VendorID"],
            dimension_name="vendor",
            sort_columns=["VendorID", "anomaly_type"],
        ),
        "anomaly_by_payment_type.csv": aggregate_anomaly_rates(
            df,
            group_columns=["payment_type", "payment_type_label"],
            dimension_name="payment_type",
            sort_columns=["payment_type", "anomaly_type"],
        ),
    }

    for filename, table in table_map.items():
        table.to_csv(REPORTS_TABLES_DIR / filename, index=False)

    combined_summary = pd.concat(table_map.values(), ignore_index=True, sort=False)
    combined_summary.to_csv(REPORTS_TABLES_DIR / "anomaly_summary.csv", index=False)
    table_map["anomaly_summary.csv"] = combined_summary

    return table_map


def _plot_top_pickup_zones(table_map: dict[str, pd.DataFrame]) -> None:
    zone_summary = table_map["anomaly_by_pickup_zone.csv"]
    top_zones = zone_summary[
        (zone_summary["anomaly_type"] == "is_any_operational_anomaly")
        & (zone_summary["total_trips"] >= 1000)
    ].nlargest(15, "anomaly_rate")

    top_zones = top_zones.assign(zone_label=top_zones["pickup_zone"] + " (" + top_zones["pickup_borough"] + ")")
    top_zones = top_zones.sort_values("anomaly_rate", ascending=True)
    _save_horizontal_bar_chart(
        top_zones,
        label_col="zone_label",
        value_col="anomaly_rate",
        title="Top Pickup Zones by Operational Anomaly Rate",
        output_path=REPORTS_FIGURES_DIR / "top_pickup_zones_by_anomaly_rate.svg",
    )


def _plot_hourly_trends(table_map: dict[str, pd.DataFrame]) -> None:
    hour_summary = table_map["anomaly_by_hour_of_day.csv"]
    chart_data = hour_summary[
        hour_summary["anomaly_type"].isin(
            ["is_zero_or_negative_distance", "is_zero_or_negative_fare", "is_any_operational_anomaly"]
        )
    ].copy()
    chart_data = chart_data[chart_data["pickup_hour_of_day_label"] != "Unknown"]
    chart_data["pickup_hour_of_day_label"] = chart_data["pickup_hour_of_day_label"].astype(int)

    chart_series = []
    for anomaly_type, label, color in [
        ("is_any_operational_anomaly", "Any operational anomaly", "#2f6690"),
        ("is_zero_or_negative_distance", "Non-positive distance", "#c96f37"),
        ("is_zero_or_negative_fare", "Non-positive fare", "#d1495b"),
    ]:
        subset = chart_data[chart_data["anomaly_type"] == anomaly_type].sort_values("pickup_hour_of_day_label")
        chart_series.append((label, subset, color))

    _save_line_chart(
        chart_series=chart_series,
        x_col="pickup_hour_of_day_label",
        y_col="anomaly_rate",
        title="Operational Anomaly Trends by Hour of Day",
        output_path=REPORTS_FIGURES_DIR / "anomaly_trends_by_hour_of_day.svg",
    )


def _plot_borough_trends(table_map: dict[str, pd.DataFrame]) -> None:
    borough_summary = table_map["anomaly_by_pickup_borough.csv"]
    chart_data = borough_summary[borough_summary["anomaly_type"] == "is_any_operational_anomaly"].copy()
    chart_data = chart_data.sort_values("anomaly_rate", ascending=False)

    _save_vertical_bar_chart(
        chart_data,
        label_col="pickup_borough",
        value_col="anomaly_rate",
        title="Operational Anomaly Rate by Pickup Borough",
        output_path=REPORTS_FIGURES_DIR / "anomaly_trends_by_pickup_borough.svg",
        color="#4a7c59",
    )


def _plot_vendor_comparison(table_map: dict[str, pd.DataFrame]) -> None:
    vendor_summary = table_map["anomaly_by_vendor.csv"]
    chart_data = vendor_summary[
        vendor_summary["anomaly_type"].isin(["is_any_operational_anomaly", "is_invalid_timestamp"])
    ].copy()

    pivoted = chart_data.pivot(index="VendorID", columns="anomaly_type", values="anomaly_rate").fillna(0)
    pivoted = pivoted.rename(
        columns={
            "is_any_operational_anomaly": "Any operational anomaly",
            "is_invalid_timestamp": "Invalid timestamp",
        }
    )

    vendor_table = pivoted.reset_index()
    _save_grouped_bar_chart(
        vendor_table,
        category_col="VendorID",
        series_specs=[
            ("Any operational anomaly", "Any operational anomaly", "#2f6690"),
            ("Invalid timestamp", "Invalid timestamp", "#d1495b"),
        ],
        title="Vendor-Level Operational Anomaly Comparison",
        output_path=REPORTS_FIGURES_DIR / "vendor_level_anomaly_comparison.svg",
    )


def save_figures(table_map: dict[str, pd.DataFrame]) -> None:
    """Save the core anomaly figures used in the notebook."""
    _plot_top_pickup_zones(table_map)
    _plot_hourly_trends(table_map)
    _plot_borough_trends(table_map)
    _plot_vendor_comparison(table_map)


def run_anomaly_analysis() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run the full operational anomaly analysis workflow."""
    _ensure_output_dirs()
    df = load_flagged_anomaly_data()
    table_map = save_summary_tables(df)
    save_figures(table_map)
    return df, table_map


def main() -> None:
    df, table_map = run_anomaly_analysis()
    overall = table_map["anomaly_overall_summary.csv"].copy()
    overall["anomaly_rate"] = overall["anomaly_rate"].map(lambda value: f"{value:.2%}")

    print("Operational anomaly analysis completed.")
    print(f"Rows analyzed: {len(df):,}")
    print(f"Summary tables saved to: {REPORTS_TABLES_DIR}")
    print(f"Figures saved to: {REPORTS_FIGURES_DIR}")
    print("\nOverall anomaly summary:")
    print(overall[["anomaly_type", "anomaly_count", "anomaly_rate"]])


if __name__ == "__main__":
    main()
