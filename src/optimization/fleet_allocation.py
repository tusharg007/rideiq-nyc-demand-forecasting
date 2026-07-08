"""Simulate fleet allocation strategies from RideIQ 2.0 demand forecasts."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.append(str(PROJECT_ROOT_FALLBACK))

try:
    from ..data.load_data import PROJECT_ROOT
except ImportError:
    from src.data.load_data import PROJECT_ROOT


VALIDATION_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "tables" / "ml_best_model_predictions_validation.csv"
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "tables" / "ml_best_model_predictions_test.csv"
FEATURE_TABLE_PATH = PROJECT_ROOT / "data" / "processed" / "hourly_zone_demand_features.parquet"
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "fleet_optimization"

SUPPLY_RATIO = 0.85
STRATEGY_ORDER = [
    "equal_allocation_baseline",
    "historical_average_allocation_baseline",
    "last_week_allocation_baseline",
    "ml_forecast_allocation",
]
HIGH_DEMAND_ZONE_COUNT = 25
PREDICTION_JOIN_KEYS = ["datetime_hour", "PULocationID", "pickup_zone", "pickup_borough", "service_zone", "split"]


def _ensure_output_dirs() -> None:
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_predictions() -> pd.DataFrame:
    validation_df = pd.read_csv(VALIDATION_PREDICTIONS_PATH, parse_dates=["datetime_hour"])
    test_df = pd.read_csv(TEST_PREDICTIONS_PATH, parse_dates=["datetime_hour"])
    return pd.concat([validation_df, test_df], ignore_index=True)


def load_feature_context() -> pd.DataFrame:
    feature_columns = ["datetime_hour", "PULocationID", "split", "lag_168h_pickup_count", "pickup_count", "pickup_zone", "pickup_borough", "service_zone"]
    df = pd.read_parquet(FEATURE_TABLE_PATH, columns=feature_columns)
    df["datetime_hour"] = pd.to_datetime(df["datetime_hour"])
    return df


def prepare_allocation_frame(predictions_df: pd.DataFrame, feature_df: pd.DataFrame) -> pd.DataFrame:
    output = predictions_df.copy()
    output["datetime_hour"] = pd.to_datetime(output["datetime_hour"])
    output["PULocationID"] = output["PULocationID"].astype(str)
    output["pickup_zone"] = output["pickup_zone"].astype(str)
    output["pickup_borough"] = output["pickup_borough"].astype(str)
    output["service_zone"] = output["service_zone"].astype(str)

    feature_context = feature_df.copy()
    feature_context["datetime_hour"] = pd.to_datetime(feature_context["datetime_hour"])
    feature_context["PULocationID"] = feature_context["PULocationID"].astype(str)
    feature_context["pickup_zone"] = feature_context["pickup_zone"].astype(str)
    feature_context["pickup_borough"] = feature_context["pickup_borough"].astype(str)
    feature_context["service_zone"] = feature_context["service_zone"].astype(str)

    output = output.merge(
        feature_context[PREDICTION_JOIN_KEYS + ["lag_168h_pickup_count"]],
        on=PREDICTION_JOIN_KEYS,
        how="left",
    )

    train_zone_average = (
        feature_context[feature_context["split"] == "train"]
        .groupby(["PULocationID", "pickup_zone", "pickup_borough", "service_zone"], dropna=False)["pickup_count"]
        .mean()
        .rename("historical_average_demand")
        .reset_index()
    )
    output = output.merge(
        train_zone_average,
        on=["PULocationID", "pickup_zone", "pickup_borough", "service_zone"],
        how="left",
    )

    output["lag_168h_pickup_count"] = output["lag_168h_pickup_count"].fillna(0.0).clip(lower=0.0)
    output["historical_average_demand"] = output["historical_average_demand"].fillna(0.0).clip(lower=0.0)
    output["prediction"] = output["prediction"].fillna(0.0).clip(lower=0.0)
    output["pickup_count"] = output["pickup_count"].fillna(0.0).clip(lower=0.0)
    output["hour"] = output["datetime_hour"].dt.hour.astype(int)
    output["day_of_week"] = output["datetime_hour"].dt.dayofweek.astype(int)
    output["day_name"] = output["datetime_hour"].dt.day_name()
    return output


def build_strategy_weights(hour_df: pd.DataFrame) -> dict[str, np.ndarray]:
    zone_count = len(hour_df)
    return {
        "equal_allocation_baseline": np.ones(zone_count, dtype=float),
        "historical_average_allocation_baseline": hour_df["historical_average_demand"].to_numpy(dtype=float),
        "last_week_allocation_baseline": hour_df["lag_168h_pickup_count"].to_numpy(dtype=float),
        "ml_forecast_allocation": hour_df["prediction"].to_numpy(dtype=float),
    }


def allocate_integer_supply(weights: np.ndarray, total_supply: int) -> np.ndarray:
    zone_count = len(weights)
    if total_supply <= 0 or zone_count == 0:
        return np.zeros(zone_count, dtype=int)

    clean_weights = np.nan_to_num(weights.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    clean_weights = np.clip(clean_weights, a_min=0.0, a_max=None)

    if float(clean_weights.sum()) <= 0.0:
        clean_weights = np.ones(zone_count, dtype=float)

    raw_allocation = clean_weights / clean_weights.sum() * total_supply
    allocated = np.floor(raw_allocation).astype(int)
    remainder = int(total_supply - allocated.sum())

    if remainder > 0:
        fractional = raw_allocation - allocated
        add_indices = np.argsort(-fractional)[:remainder]
        allocated[add_indices] += 1

    return allocated


def simulate_hour(hour_df: pd.DataFrame, supply_ratio: float) -> list[pd.DataFrame]:
    total_actual_demand = float(hour_df["pickup_count"].sum())
    total_supply = int(round(total_actual_demand * supply_ratio))
    strategy_results: list[pd.DataFrame] = []

    for strategy_name, weights in build_strategy_weights(hour_df).items():
        allocated = allocate_integer_supply(weights, total_supply)
        strategy_df = hour_df.copy()
        strategy_df["strategy_name"] = strategy_name
        strategy_df["supply_ratio"] = supply_ratio
        strategy_df["total_hourly_supply"] = total_supply
        strategy_df["allocated_drivers"] = allocated.astype(int)
        strategy_df["served_demand"] = np.minimum(strategy_df["pickup_count"], strategy_df["allocated_drivers"])
        strategy_df["unmet_demand"] = np.maximum(strategy_df["pickup_count"] - strategy_df["allocated_drivers"], 0.0)
        strategy_df["idle_drivers"] = np.maximum(strategy_df["allocated_drivers"] - strategy_df["pickup_count"], 0.0)
        strategy_results.append(strategy_df)

    return strategy_results


def simulate_allocation_strategies(df: pd.DataFrame, supply_ratio: float = SUPPLY_RATIO) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    for (_, _), hour_df in df.groupby(["split", "datetime_hour"], sort=True):
        outputs.extend(simulate_hour(hour_df.reset_index(drop=True), supply_ratio))
    return pd.concat(outputs, ignore_index=True)


def summarize_allocation_group(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    grouped = (
        df.groupby(group_columns, dropna=False)
        .agg(
            row_count=("pickup_count", "size"),
            total_actual_demand=("pickup_count", "sum"),
            total_allocated_drivers=("allocated_drivers", "sum"),
            served_demand=("served_demand", "sum"),
            unmet_demand=("unmet_demand", "sum"),
            idle_drivers=("idle_drivers", "sum"),
        )
        .reset_index()
    )
    grouped["service_rate"] = np.where(
        grouped["total_actual_demand"] == 0,
        0.0,
        grouped["served_demand"] / grouped["total_actual_demand"],
    )
    grouped["unmet_demand_rate"] = np.where(
        grouped["total_actual_demand"] == 0,
        0.0,
        grouped["unmet_demand"] / grouped["total_actual_demand"],
    )
    grouped["idle_driver_rate"] = np.where(
        grouped["total_allocated_drivers"] == 0,
        0.0,
        grouped["idle_drivers"] / grouped["total_allocated_drivers"],
    )
    return grouped


def build_overall_metrics(allocation_df: pd.DataFrame) -> pd.DataFrame:
    metrics_df = summarize_allocation_group(allocation_df, ["split", "strategy_name"])
    return metrics_df.sort_values(["split", "service_rate", "strategy_name"], ascending=[True, False, True]).reset_index(drop=True)


def build_hour_metrics(allocation_df: pd.DataFrame) -> pd.DataFrame:
    metrics_df = summarize_allocation_group(allocation_df, ["split", "strategy_name", "hour"])
    return metrics_df.sort_values(["split", "strategy_name", "hour"]).reset_index(drop=True)


def build_borough_metrics(allocation_df: pd.DataFrame) -> pd.DataFrame:
    metrics_df = summarize_allocation_group(allocation_df, ["split", "strategy_name", "pickup_borough"])
    return metrics_df.sort_values(["split", "strategy_name", "pickup_borough"]).reset_index(drop=True)


def build_demand_bucket_metrics(allocation_df: pd.DataFrame) -> pd.DataFrame:
    metrics_df = summarize_allocation_group(allocation_df, ["split", "strategy_name", "demand_bucket"])
    return metrics_df.sort_values(["split", "strategy_name", "demand_bucket"]).reset_index(drop=True)


def build_high_demand_zone_metrics(allocation_df: pd.DataFrame) -> pd.DataFrame:
    top_zones = (
        allocation_df.groupby(["PULocationID", "pickup_zone", "pickup_borough"], dropna=False)["pickup_count"]
        .sum()
        .reset_index()
        .sort_values("pickup_count", ascending=False)
        .head(HIGH_DEMAND_ZONE_COUNT)
    )
    scoped_df = allocation_df.merge(top_zones[["PULocationID", "pickup_zone", "pickup_borough"]], on=["PULocationID", "pickup_zone", "pickup_borough"], how="inner")
    metrics_df = summarize_allocation_group(scoped_df, ["split", "strategy_name", "PULocationID", "pickup_zone", "pickup_borough"])
    return metrics_df.sort_values(["split", "strategy_name", "pickup_borough", "pickup_zone"]).reset_index(drop=True)


def build_zone_recommendation_sample(allocation_df: pd.DataFrame) -> pd.DataFrame:
    citywide_hour = (
        allocation_df[allocation_df["split"] == "test"]
        .groupby("datetime_hour", dropna=False)["pickup_count"]
        .sum()
        .reset_index()
        .sort_values("pickup_count", ascending=False)
        .iloc[0]
    )
    sample_hour = pd.Timestamp(citywide_hour["datetime_hour"])
    sample_df = allocation_df[allocation_df["datetime_hour"] == sample_hour].copy()

    strategy_columns = []
    wide_df = sample_df[PREDICTION_JOIN_KEYS + ["pickup_count", "prediction"]].drop_duplicates().copy()
    for strategy_name in STRATEGY_ORDER:
        strategy_slice = sample_df[sample_df["strategy_name"] == strategy_name][
            ["datetime_hour", "PULocationID", "pickup_zone", "pickup_borough", "service_zone", "allocated_drivers", "served_demand", "unmet_demand", "idle_drivers"]
        ].rename(
            columns={
                "allocated_drivers": f"{strategy_name}_allocated_drivers",
                "served_demand": f"{strategy_name}_served_demand",
                "unmet_demand": f"{strategy_name}_unmet_demand",
                "idle_drivers": f"{strategy_name}_idle_drivers",
            }
        )
        wide_df = wide_df.merge(
            strategy_slice,
            on=["datetime_hour", "PULocationID", "pickup_zone", "pickup_borough", "service_zone"],
            how="left",
        )
        strategy_columns.append(f"{strategy_name}_allocated_drivers")

    wide_df["sample_hour_total_actual_demand"] = float(citywide_hour["pickup_count"])
    wide_df["sample_hour_total_available_drivers"] = int(round(float(citywide_hour["pickup_count"]) * SUPPLY_RATIO))
    wide_df = wide_df.sort_values(["pickup_count", "prediction"], ascending=[False, False]).head(30).reset_index(drop=True)
    return wide_df


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f7f5ef" />'
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def _write_svg(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def save_strategy_metric_chart(metrics_df: pd.DataFrame, value_col: str, title: str, output_name: str) -> None:
    chart_df = metrics_df.copy()
    chart_df["label"] = chart_df["split"] + " - " + chart_df["strategy_name"]
    chart_df["strategy_name"] = pd.Categorical(chart_df["strategy_name"], categories=STRATEGY_ORDER, ordered=True)
    chart_df = chart_df.sort_values(["split", "strategy_name"])

    width = 1100
    height = 620
    left_margin = 90
    right_margin = 40
    top_margin = 80
    bottom_margin = 180
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    bar_slot = chart_width / max(len(chart_df), 1)
    bar_width = bar_slot * 0.62
    max_value = max(float(chart_df[value_col].max()), 1e-9)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{tick_value:.1%}</text>')

    for idx, row in enumerate(chart_df.itertuples(index=False), start=0):
        x = left_margin + idx * bar_slot + (bar_slot - bar_width) / 2
        value = float(getattr(row, value_col))
        bar_height = chart_height * (value / max_value)
        y = top_margin + chart_height - bar_height
        color = "#2f6690" if row.split == "validation" else "#4a7c59"
        parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{color}" rx="3" />')
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{top_margin + chart_height + 24}" text-anchor="end" transform="rotate(35 {x + bar_width / 2} {top_margin + chart_height + 24})" font-family="Arial" font-size="11" fill="#1f2933">{escape(str(row.label))}</text>'
        )
        parts.append(f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{value:.1%}</text>')

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), title))


def save_hour_chart(hour_df: pd.DataFrame, value_col: str, title: str, output_name: str) -> None:
    chart_df = hour_df[hour_df["split"] == "test"].copy()
    chart_df["strategy_name"] = pd.Categorical(chart_df["strategy_name"], categories=STRATEGY_ORDER, ordered=True)
    chart_df = chart_df.sort_values(["strategy_name", "hour"])

    width = 1200
    height = 700
    left_margin = 80
    right_margin = 40
    top_margin = 80
    bottom_margin = 80
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_value = max(float(chart_df[value_col].max()), 1e-9)
    colors = {
        "equal_allocation_baseline": "#d1495b",
        "historical_average_allocation_baseline": "#edae49",
        "last_week_allocation_baseline": "#00798c",
        "ml_forecast_allocation": "#2f6690",
    }

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{tick_value:.1%}</text>')

    legend_x = 90
    for strategy_name in STRATEGY_ORDER:
        strategy_slice = chart_df[chart_df["strategy_name"] == strategy_name]
        points = []
        for row in strategy_slice.itertuples(index=False):
            x = left_margin + chart_width * (row.hour / 23 if 23 else 0)
            value = float(getattr(row, value_col))
            y = top_margin + chart_height - chart_height * (value / max_value)
            points.append(f"{x},{y}")
        parts.append(f'<polyline fill="none" stroke="{colors[strategy_name]}" stroke-width="3" points="{" ".join(points)}" />')
        parts.append(f'<rect x="{legend_x}" y="48" width="14" height="14" fill="{colors[strategy_name]}" rx="2" />')
        parts.append(f'<text x="{legend_x + 20}" y="60" font-family="Arial" font-size="12" fill="#1f2933">{escape(strategy_name)}</text>')
        legend_x += 250

    for hour in range(24):
        x = left_margin + chart_width * (hour / 23 if 23 else 0)
        parts.append(f'<text x="{x}" y="{height - 20}" text-anchor="middle" font-family="Arial" font-size="10" fill="#52606d">{hour}</text>')

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), title))


def save_borough_chart(borough_df: pd.DataFrame, output_name: str) -> None:
    chart_df = borough_df[borough_df["split"] == "test"].copy()
    chart_df["strategy_name"] = pd.Categorical(chart_df["strategy_name"], categories=STRATEGY_ORDER, ordered=True)
    chart_df = chart_df.sort_values(["pickup_borough", "strategy_name"])
    boroughs = list(chart_df["pickup_borough"].drop_duplicates())

    width = 1200
    height = 680
    left_margin = 100
    right_margin = 40
    top_margin = 80
    bottom_margin = 180
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    borough_slot = chart_width / max(len(boroughs), 1)
    group_width = borough_slot * 0.8
    bar_width = group_width / max(len(STRATEGY_ORDER), 1)
    max_value = max(float(chart_df["unmet_demand_rate"].max()), 1e-9)
    colors = ["#d1495b", "#edae49", "#00798c", "#2f6690"]

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{tick_value:.1%}</text>')

    for borough_idx, borough in enumerate(boroughs):
        borough_slice = chart_df[chart_df["pickup_borough"] == borough]
        group_left = left_margin + borough_idx * borough_slot + (borough_slot - group_width) / 2
        for strategy_idx, strategy_name in enumerate(STRATEGY_ORDER):
            row = borough_slice[borough_slice["strategy_name"] == strategy_name].iloc[0]
            x = group_left + strategy_idx * bar_width
            value = float(row["unmet_demand_rate"])
            bar_height = chart_height * (value / max_value)
            y = top_margin + chart_height - bar_height
            parts.append(f'<rect x="{x}" y="{y}" width="{bar_width - 2}" height="{bar_height}" fill="{colors[strategy_idx]}" rx="2" />')
        label_x = group_left + group_width / 2
        parts.append(f'<text x="{label_x}" y="{top_margin + chart_height + 26}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{escape(str(borough))}</text>')

    legend_x = 120
    for color, strategy_name in zip(colors, STRATEGY_ORDER):
        parts.append(f'<rect x="{legend_x}" y="{height - 44}" width="14" height="14" fill="{color}" rx="2" />')
        parts.append(f'<text x="{legend_x + 20}" y="{height - 32}" font-family="Arial" font-size="11" fill="#1f2933">{escape(strategy_name)}</text>')
        legend_x += 230

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), "Test Unmet Demand Rate by Borough"))


def save_sample_zone_chart(sample_df: pd.DataFrame, output_name: str) -> None:
    chart_df = sample_df.head(12).copy().iloc[::-1]
    width = 1300
    height = max(520, 140 + len(chart_df) * 30)
    left_margin = 380
    right_margin = 90
    top_margin = 80
    chart_width = width - left_margin - right_margin
    max_value = max(float(chart_df["ml_forecast_allocation_allocated_drivers"].max()), float(chart_df["pickup_count"].max()), 1.0)

    parts = []
    for idx, row in enumerate(chart_df.itertuples(index=False), start=0):
        y = top_margin + idx * 30
        label = escape(f"{row.pickup_zone} ({row.pickup_borough})")
        actual_value = float(row.pickup_count)
        ml_value = float(row.ml_forecast_allocation_allocated_drivers)
        actual_width = chart_width * (actual_value / max_value)
        ml_width = chart_width * (ml_value / max_value)
        parts.append(f'<text x="{left_margin - 10}" y="{y + 15}" text-anchor="end" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>')
        parts.append(f'<rect x="{left_margin}" y="{y}" width="{actual_width}" height="10" fill="#d1495b" rx="2" />')
        parts.append(f'<rect x="{left_margin}" y="{y + 12}" width="{ml_width}" height="10" fill="#2f6690" rx="2" />')
        parts.append(f'<text x="{left_margin + max(actual_width, ml_width) + 8}" y="{y + 16}" font-family="Arial" font-size="11" fill="#1f2933">actual {actual_value:.0f} / ml alloc {ml_value:.0f}</text>')

    parts.append('<rect x="420" y="46" width="14" height="14" fill="#d1495b" rx="2" />')
    parts.append('<text x="440" y="58" font-family="Arial" font-size="12" fill="#1f2933">actual demand</text>')
    parts.append('<rect x="560" y="46" width="14" height="14" fill="#2f6690" rx="2" />')
    parts.append('<text x="580" y="58" font-family="Arial" font-size="12" fill="#1f2933">ml allocation</text>')

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), "Sample Zone Allocation for a High-Demand Test Hour"))


def save_figures(
    overall_metrics: pd.DataFrame,
    hour_metrics: pd.DataFrame,
    borough_metrics: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> None:
    save_strategy_metric_chart(overall_metrics, "service_rate", "Service Rate by Allocation Strategy", "service_rate_by_strategy.svg")
    save_strategy_metric_chart(overall_metrics, "unmet_demand_rate", "Unmet Demand Rate by Allocation Strategy", "unmet_demand_rate_by_strategy.svg")
    save_strategy_metric_chart(overall_metrics, "idle_driver_rate", "Idle Driver Rate by Allocation Strategy", "idle_driver_rate_by_strategy.svg")
    save_hour_chart(hour_metrics, "service_rate", "Test Service Rate by Hour", "service_rate_by_hour.svg")
    save_borough_chart(borough_metrics, "unmet_demand_by_borough.svg")
    save_sample_zone_chart(sample_df, "sample_zone_allocation_high_demand_hour.svg")


def run_fleet_allocation_workflow(supply_ratio: float = SUPPLY_RATIO) -> dict[str, pd.DataFrame]:
    _ensure_output_dirs()
    prediction_df = load_predictions()
    feature_df = load_feature_context()
    allocation_base = prepare_allocation_frame(prediction_df, feature_df)
    allocation_df = simulate_allocation_strategies(allocation_base, supply_ratio=supply_ratio)

    overall_metrics = build_overall_metrics(allocation_df)
    hour_metrics = build_hour_metrics(allocation_df)
    borough_metrics = build_borough_metrics(allocation_df)
    demand_bucket_metrics = build_demand_bucket_metrics(allocation_df)
    high_demand_zone_metrics = build_high_demand_zone_metrics(allocation_df)
    sample_df = build_zone_recommendation_sample(allocation_df)

    outputs = {
        "fleet_allocation_metrics.csv": overall_metrics,
        "fleet_allocation_by_hour.csv": hour_metrics,
        "fleet_allocation_by_borough.csv": borough_metrics,
        "fleet_allocation_by_demand_bucket.csv": demand_bucket_metrics,
        "fleet_allocation_high_demand_zones.csv": high_demand_zone_metrics,
        "fleet_allocation_zone_recommendations_sample.csv": sample_df,
    }

    for output_name, output_df in outputs.items():
        output_df.to_csv(REPORTS_TABLES_DIR / output_name, index=False)

    save_figures(overall_metrics, hour_metrics, borough_metrics, sample_df)
    return outputs


def main() -> None:
    outputs = run_fleet_allocation_workflow()
    print("Fleet allocation optimization simulation completed.")
    print(f"Metrics saved to: {REPORTS_TABLES_DIR / 'fleet_allocation_metrics.csv'}")
    print("\nGenerated tables:")
    for output_name in outputs:
        print(f"- {output_name}")


if __name__ == "__main__":
    main()
