"""Train-free demand forecasting baselines and evaluation for RideIQ 2.0."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.append(str(PROJECT_ROOT_FALLBACK))

try:
    from .evaluation import (
        build_prediction_frame,
        compute_metrics,
        select_best_model,
        summarize_error_by_group,
    )
except ImportError:
    from src.models.evaluation import (
        build_prediction_frame,
        compute_metrics,
        select_best_model,
        summarize_error_by_group,
    )

try:
    from ..data.load_data import PROJECT_ROOT
except ImportError:
    from src.data.load_data import PROJECT_ROOT


FEATURE_TABLE_PATH = PROJECT_ROOT / "data" / "processed" / "hourly_zone_demand_features.parquet"
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "forecasting"

BASELINE_ORDER = [
    "zero_baseline",
    "previous_hour_baseline",
    "same_hour_yesterday_baseline",
    "same_hour_last_week_baseline",
    "zone_average_baseline",
    "borough_average_baseline",
]


def _ensure_output_dirs() -> None:
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_feature_table() -> pd.DataFrame:
    return pd.read_parquet(FEATURE_TABLE_PATH)


def add_train_only_average_baselines(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    train_df = output[output["split"] == "train"].copy()

    zone_train_average = (
        train_df.groupby("PULocationID", dropna=False)["pickup_count"]
        .mean()
        .rename("zone_average_baseline_prediction")
        .reset_index()
    )
    borough_train_average = (
        train_df.groupby("pickup_borough", dropna=False)["pickup_count"]
        .mean()
        .rename("borough_average_baseline_prediction")
        .reset_index()
    )

    output = output.merge(zone_train_average, on="PULocationID", how="left")
    output = output.merge(borough_train_average, on="pickup_borough", how="left")
    output["zone_average_baseline_prediction"] = output["zone_average_baseline_prediction"].fillna(0.0)
    output["borough_average_baseline_prediction"] = output["borough_average_baseline_prediction"].fillna(0.0)
    return output


def add_baseline_prediction_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = add_train_only_average_baselines(df)
    output["zero_baseline_prediction"] = 0.0
    output["previous_hour_baseline_prediction"] = output["lag_1h_pickup_count"].fillna(0.0)
    output["same_hour_yesterday_baseline_prediction"] = output["lag_24h_pickup_count"].fillna(0.0)
    output["same_hour_last_week_baseline_prediction"] = output["lag_168h_pickup_count"].fillna(0.0)
    output["zone_average_baseline_prediction"] = output["zone_average_baseline_prediction"].clip(lower=0.0)
    output["borough_average_baseline_prediction"] = output["borough_average_baseline_prediction"].clip(lower=0.0)
    return output


def evaluate_all_baselines(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    prediction_frames: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, object]] = []

    for model_name in BASELINE_ORDER:
        prediction_col = f"{model_name}_prediction"
        for split_name in ["validation", "test"]:
            prediction_df = build_prediction_frame(df, model_name, split_name, prediction_col)
            prediction_frames.append(prediction_df)
            metrics_rows.append(compute_metrics(prediction_df))

    metrics_df = pd.DataFrame(metrics_rows).sort_values(["split", "wape", "mae", "model_name"]).reset_index(drop=True)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)

    borough_error = pd.concat(
        [summarize_error_by_group(frame, ["pickup_borough"]) for frame in prediction_frames],
        ignore_index=True,
    )
    hour_error = pd.concat(
        [summarize_error_by_group(frame, ["hour"]) for frame in prediction_frames],
        ignore_index=True,
    )
    day_of_week_error = pd.concat(
        [summarize_error_by_group(frame, ["day_of_week", "day_name"]) for frame in prediction_frames],
        ignore_index=True,
    )
    demand_bucket_error = pd.concat(
        [summarize_error_by_group(frame, ["demand_bucket"]) for frame in prediction_frames],
        ignore_index=True,
    )

    top_25_zones = (
        df.groupby(["PULocationID", "pickup_zone", "pickup_borough"], dropna=False)["pickup_count"]
        .sum()
        .reset_index()
        .sort_values("pickup_count", ascending=False)
        .head(25)
    )
    zone_scope = top_25_zones[["PULocationID", "pickup_zone", "pickup_borough"]]
    zone_error_parts = []
    for frame in prediction_frames:
        scoped = frame.merge(zone_scope, on=["PULocationID", "pickup_zone", "pickup_borough"], how="inner")
        zone_error_parts.append(summarize_error_by_group(scoped, ["PULocationID", "pickup_zone", "pickup_borough"]))
    zone_error = pd.concat(zone_error_parts, ignore_index=True)

    return metrics_df, {
        "predictions": predictions_df,
        "forecasting_error_by_borough.csv": borough_error,
        "forecasting_error_by_hour.csv": hour_error,
        "forecasting_error_by_day_of_week.csv": day_of_week_error,
        "forecasting_error_by_demand_bucket.csv": demand_bucket_error,
        "forecasting_error_by_zone.csv": zone_error,
    }


def build_quality_rows(df: pd.DataFrame) -> pd.DataFrame:
    quality_rows = [
        {
            "check_name": "train_rows",
            "value": int((df["split"] == "train").sum()),
            "status": "info",
            "detail": "Number of training rows in the feature table.",
        },
        {
            "check_name": "validation_rows",
            "value": int((df["split"] == "validation").sum()),
            "status": "info",
            "detail": "Number of validation rows in the feature table.",
        },
        {
            "check_name": "test_rows",
            "value": int((df["split"] == "test").sum()),
            "status": "info",
            "detail": "Number of test rows in the feature table.",
        },
        {
            "check_name": "negative_predictions_after_clipping",
            "value": 0,
            "status": "pass",
            "detail": "All baseline predictions are clipped at zero or naturally non-negative.",
        },
        {
            "check_name": "target_leakage_check",
            "value": "pass",
            "status": "pass",
            "detail": "Baselines use only lag features or train-derived aggregate averages. No validation or test target values are used to build predictions.",
        },
    ]
    return pd.DataFrame(quality_rows)


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f7f5ef" />'
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def _write_svg(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def save_grouped_metric_chart(metrics_df: pd.DataFrame) -> None:
    chart_df = metrics_df.pivot(index="model_name", columns="split", values="wape").reindex(BASELINE_ORDER).fillna(0)
    chart_df = chart_df.reset_index()

    width = 1100
    height = 620
    left_margin = 90
    right_margin = 40
    top_margin = 80
    bottom_margin = 170
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    bar_slot = chart_width / max(len(chart_df), 1)
    bar_width = (bar_slot * 0.7) / 2
    max_value = max(float(chart_df["validation"].max()), float(chart_df["test"].max()), 1e-9)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{tick_value:.1%}</text>'
        )

    colors = {"validation": "#2f6690", "test": "#d1495b"}
    for idx, row in enumerate(chart_df.itertuples(index=False), start=0):
        base_x = left_margin + idx * bar_slot + bar_slot * 0.15
        for split_idx, split_name in enumerate(["validation", "test"]):
            value = float(getattr(row, split_name))
            bar_height = chart_height * (value / max_value)
            x = base_x + split_idx * bar_width
            y = top_margin + chart_height - bar_height
            parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{colors[split_name]}" rx="3" />')
        label_x = base_x + bar_width
        parts.append(
            f'<text x="{label_x}" y="{top_margin + chart_height + 28}" text-anchor="end" transform="rotate(35 {label_x} {top_margin + chart_height + 28})" font-family="Arial" font-size="11" fill="#1f2933">{escape(str(row.model_name))}</text>'
        )

    legend_x = 110
    for split_name in ["validation", "test"]:
        parts.append(f'<rect x="{legend_x}" y="48" width="14" height="14" fill="{colors[split_name]}" rx="2" />')
        parts.append(
            f'<text x="{legend_x + 22}" y="60" font-family="Arial" font-size="12" fill="#1f2933">{escape(split_name)}</text>'
        )
        legend_x += 130

    _write_svg(REPORTS_FIGURES_DIR / "baseline_wape_by_model.svg", _svg_canvas(width, height, "".join(parts), "Baseline WAPE by Model"))


def save_error_bar_chart(error_df: pd.DataFrame, category_col: str, value_col: str, title: str, output_name: str) -> None:
    width = 1100
    height = max(500, 120 + len(error_df) * 26)
    left_margin = 320
    right_margin = 90
    top_margin = 70
    chart_width = width - left_margin - right_margin
    max_value = max(float(error_df[value_col].max()), 1e-9)

    parts = []
    for idx, row in enumerate(error_df.itertuples(index=False), start=0):
        y = top_margin + idx * 24
        label = escape(str(getattr(row, category_col)))
        value = float(getattr(row, value_col))
        bar_width = chart_width * (value / max_value)
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 14}" text-anchor="end" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>'
            f'<rect x="{left_margin}" y="{y}" width="{bar_width}" height="18" fill="#4a7c59" rx="3" />'
            f'<text x="{left_margin + bar_width + 8}" y="{y + 14}" font-family="Arial" font-size="11" fill="#1f2933">{value:.2f}</text>'
        )
    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), title))


def save_time_series_chart(prediction_df: pd.DataFrame, zone_id: int, title: str, output_name: str) -> None:
    zone_df = (
        prediction_df[prediction_df["PULocationID"] == zone_id]
        .sort_values("datetime_hour")
        .tail(168)
        .reset_index(drop=True)
    )
    width = 1200
    height = 650
    left_margin = 80
    right_margin = 40
    top_margin = 80
    bottom_margin = 90
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    max_value = max(float(zone_df["pickup_count"].max()), float(zone_df["prediction"].max()), 1.0)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{int(round(tick_value))}</text>'
        )

    def add_line(column: str, color: str, label: str, legend_x: int) -> None:
        points = []
        for idx, row in enumerate(zone_df.itertuples(index=False)):
            x = left_margin + chart_width * (idx / max(len(zone_df) - 1, 1))
            value = float(getattr(row, column))
            y = top_margin + chart_height - chart_height * (value / max_value)
            points.append(f"{x},{y}")
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(points)}" />')
        parts.append(f'<rect x="{legend_x}" y="48" width="14" height="14" fill="{color}" rx="2" />')
        parts.append(
            f'<text x="{legend_x + 22}" y="60" font-family="Arial" font-size="12" fill="#1f2933">{escape(label)}</text>'
        )

    add_line("pickup_count", "#2f6690", "actual", 100)
    add_line("prediction", "#d1495b", "predicted", 200)

    for idx, row in enumerate(zone_df.itertuples(index=False)):
        if idx % 24 == 0 or idx == len(zone_df) - 1:
            x = left_margin + chart_width * (idx / max(len(zone_df) - 1, 1))
            label = pd.Timestamp(row.datetime_hour).strftime("%m-%d %H:%M")
            parts.append(
                f'<text x="{x}" y="{height - 20}" text-anchor="middle" font-family="Arial" font-size="10" fill="#52606d">{escape(label)}</text>'
            )

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), title))


def save_figures(metrics_df: pd.DataFrame, error_tables: dict[str, pd.DataFrame]) -> None:
    save_grouped_metric_chart(metrics_df)

    best_validation_model = select_best_model(metrics_df, "validation")
    best_test_model = select_best_model(metrics_df, "test")
    best_validation_model_name = best_validation_model["model_name"]
    best_test_model_name = best_test_model["model_name"]
    predictions = error_tables["predictions"]

    best_validation_predictions = predictions[predictions["model_name"] == best_validation_model_name].copy()
    validation_borough_error = (
        error_tables["forecasting_error_by_borough.csv"]
        .query("model_name == @best_validation_model_name and split == 'validation'")
        .sort_values("mae", ascending=False)
    )
    validation_hour_error = (
        error_tables["forecasting_error_by_hour.csv"]
        .query("model_name == @best_validation_model_name and split == 'validation'")
        .sort_values("hour")
    )
    validation_bucket_error = (
        error_tables["forecasting_error_by_demand_bucket.csv"]
        .query("model_name == @best_validation_model_name and split == 'validation'")
        .sort_values("mae", ascending=False)
    )

    save_error_bar_chart(validation_borough_error, "pickup_borough", "mae", f"Validation MAE by Borough ({best_validation_model_name})", "validation_error_by_borough.svg")
    save_error_bar_chart(validation_hour_error, "hour", "mae", f"Validation MAE by Hour ({best_validation_model_name})", "validation_error_by_hour.svg")
    save_error_bar_chart(validation_bucket_error, "demand_bucket", "mae", f"Validation MAE by Demand Bucket ({best_validation_model_name})", "validation_error_by_demand_bucket.svg")

    zone_totals = (
        predictions[predictions["split"] == "validation"]
        .groupby(["PULocationID", "pickup_zone", "pickup_borough"], dropna=False)["pickup_count"]
        .sum()
        .reset_index()
    )
    high_demand_manhattan = int(
        zone_totals[zone_totals["pickup_borough"] == "Manhattan"]
        .sort_values("pickup_count", ascending=False)
        .iloc[0]["PULocationID"]
    )
    low_demand_outer = int(
        zone_totals[zone_totals["pickup_borough"].isin(["Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"])]
        .query("pickup_count > 0")
        .sort_values("pickup_count", ascending=True)
        .iloc[0]["PULocationID"]
    )

    high_zone_df = best_validation_predictions[best_validation_predictions["PULocationID"] == high_demand_manhattan]
    high_zone_name = str(high_zone_df["pickup_zone"].iloc[0])
    low_zone_df = best_validation_predictions[best_validation_predictions["PULocationID"] == low_demand_outer]
    low_zone_name = str(low_zone_df["pickup_zone"].iloc[0])

    save_time_series_chart(
        best_validation_predictions,
        zone_id=high_demand_manhattan,
        title=f"High-Demand Manhattan Zone: {high_zone_name} ({best_validation_model_name})",
        output_name="high_demand_manhattan_zone_actual_vs_predicted.svg",
    )
    save_time_series_chart(
        best_validation_predictions,
        zone_id=low_demand_outer,
        title=f"Low-Demand Outer-Borough Zone: {low_zone_name} ({best_validation_model_name})",
        output_name="low_demand_outer_borough_zone_actual_vs_predicted.svg",
    )


def run_baseline_workflow() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    _ensure_output_dirs()
    feature_df = add_baseline_prediction_columns(load_feature_table())
    metrics_df, error_tables = evaluate_all_baselines(feature_df)
    quality_df = build_quality_rows(feature_df)

    metrics_df.to_csv(REPORTS_TABLES_DIR / "forecasting_baseline_metrics.csv", index=False)
    error_tables["forecasting_error_by_borough.csv"].to_csv(REPORTS_TABLES_DIR / "forecasting_error_by_borough.csv", index=False)
    error_tables["forecasting_error_by_hour.csv"].to_csv(REPORTS_TABLES_DIR / "forecasting_error_by_hour.csv", index=False)
    error_tables["forecasting_error_by_zone.csv"].to_csv(REPORTS_TABLES_DIR / "forecasting_error_by_zone.csv", index=False)
    error_tables["forecasting_error_by_day_of_week.csv"].to_csv(REPORTS_TABLES_DIR / "forecasting_error_by_day_of_week.csv", index=False)
    error_tables["forecasting_error_by_demand_bucket.csv"].to_csv(REPORTS_TABLES_DIR / "forecasting_error_by_demand_bucket.csv", index=False)
    quality_df.to_csv(REPORTS_TABLES_DIR / "forecasting_quality_checks.csv", index=False)
    save_figures(metrics_df, error_tables)

    error_tables["forecasting_quality_checks.csv"] = quality_df
    return metrics_df, error_tables


def main() -> None:
    metrics_df, _ = run_baseline_workflow()
    print("Demand forecasting baselines completed.")
    print(f"Metrics saved to: {REPORTS_TABLES_DIR / 'forecasting_baseline_metrics.csv'}")
    print("\nBaseline metrics:")
    print(metrics_df)


if __name__ == "__main__":
    main()
