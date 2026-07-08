"""Train and evaluate leakage-safe ML demand forecasting models for RideIQ 2.0."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.append(str(PROJECT_ROOT_FALLBACK))

try:
    from .evaluation import (
        compute_metrics,
        select_best_model,
        summarize_error_by_group,
    )
except ImportError:
    from src.models.evaluation import (
        compute_metrics,
        select_best_model,
        summarize_error_by_group,
    )

try:
    from ..data.load_data import PROJECT_ROOT
except ImportError:
    from src.data.load_data import PROJECT_ROOT


FEATURE_TABLE_PATH = PROJECT_ROOT / "data" / "processed" / "hourly_zone_demand_features.parquet"
BASELINE_METRICS_PATH = PROJECT_ROOT / "reports" / "tables" / "forecasting_baseline_metrics.csv"
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "ml_forecasting"
MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
BEST_MODEL_ARTIFACT_PATH = MODEL_ARTIFACTS_DIR / "best_demand_model.joblib"
BEST_MODEL_METADATA_PATH = MODEL_ARTIFACTS_DIR / "best_demand_model_metadata.json"

ML_MODEL_ORDER = [
    "ridge_regression",
    "poisson_regression",
    "hist_gradient_boosting",
    "random_forest_lightweight",
]

LEAKAGE_RISK_EXCLUDED_FEATURES = [
    "zone_total_pickups_jan_mar",
    "zone_average_hourly_pickups",
    "zone_demand_rank",
    "borough_average_hourly_pickups",
]

NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "week_of_year",
    "is_rush_hour",
    "is_night",
    "is_business_hour",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "lag_1h_pickup_count",
    "lag_2h_pickup_count",
    "lag_3h_pickup_count",
    "lag_24h_pickup_count",
    "lag_168h_pickup_count",
    "rolling_3h_mean",
    "rolling_6h_mean",
    "rolling_12h_mean",
    "rolling_24h_mean",
    "rolling_168h_mean",
    "rolling_24h_std",
    "rolling_168h_std",
]

CATEGORICAL_FEATURES = ["PULocationID", "pickup_borough", "service_zone"]
LEAKAGE_SAFE_FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
TARGET_COLUMN = "pickup_count"
RANDOM_STATE = 42
RF_SAMPLE_SIZE = 120_000
REQUIRED_COLUMNS = sorted(
    {
        "datetime_hour",
        "pickup_zone",
        "pickup_borough",
        "service_zone",
        "PULocationID",
        TARGET_COLUMN,
        "split",
        "hour",
        "day_of_week",
        "day_name",
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
    }
)


def _ensure_output_dirs() -> None:
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def load_feature_table() -> pd.DataFrame:
    df = pd.read_parquet(FEATURE_TABLE_PATH, columns=REQUIRED_COLUMNS)
    df["datetime_hour"] = pd.to_datetime(df["datetime_hour"])
    return df


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    output = df
    for column in ["is_weekend", "is_rush_hour", "is_night", "is_business_hour"]:
        output[column] = output[column].astype(np.int8)
    for column in NUMERIC_FEATURES:
        output[column] = output[column].fillna(0).astype(np.float32)
    output[TARGET_COLUMN] = output[TARGET_COLUMN].astype(np.float32)
    output["PULocationID"] = output["PULocationID"].astype(str).fillna("missing")
    output["pickup_borough"] = output["pickup_borough"].astype(str).fillna("missing")
    output["service_zone"] = output["service_zone"].astype(str).fillna("missing")
    output["pickup_zone"] = output["pickup_zone"].astype(str)
    output["day_name"] = output["day_name"].astype(str)
    return output


def split_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        df[df["split"] == "train"].copy(),
        df[df["split"] == "validation"].copy(),
        df[df["split"] == "test"].copy(),
    )


def make_sparse_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CATEGORICAL_FEATURES),
        ]
    )


def make_dense_one_hot_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CATEGORICAL_FEATURES),
        ]
    )


def make_histgb_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
        ]
    )


def define_models() -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {
        "ridge_regression": Pipeline(
            [
                ("preprocessor", make_sparse_preprocessor()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "poisson_regression": Pipeline(
            [
                ("preprocessor", make_sparse_preprocessor()),
                ("model", PoissonRegressor(alpha=0.001, max_iter=300)),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocessor", make_histgb_preprocessor()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="poisson",
                        learning_rate=0.05,
                        max_depth=8,
                        max_iter=200,
                        min_samples_leaf=50,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest_lightweight": Pipeline(
            [
                ("preprocessor", make_dense_one_hot_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=60,
                        max_depth=16,
                        min_samples_leaf=4,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    return models


def build_ml_prediction_frame(
    df: pd.DataFrame,
    model_name: str,
    split_name: str,
    predictions: np.ndarray,
) -> pd.DataFrame:
    output = df.copy()
    output["model_name"] = model_name
    output["split"] = split_name
    output["prediction"] = np.clip(np.asarray(predictions, dtype=float), a_min=0.0, a_max=None)
    output["absolute_error"] = np.abs(output[TARGET_COLUMN] - output["prediction"])
    output["squared_error"] = np.square(output[TARGET_COLUMN] - output["prediction"])
    output["demand_bucket"] = pd.cut(
        output[TARGET_COLUMN],
        bins=[-0.1, 0.0, 5.0, 25.0, np.inf],
        labels=["zero demand", "low demand", "medium demand", "high demand"],
    ).astype(str)
    return output


def evaluate_candidate_models(
    models: dict[str, Pipeline],
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, pd.DataFrame]]:
    validation_rows: list[dict[str, object]] = []
    fitted_models: dict[str, Pipeline] = {}
    validation_predictions: dict[str, pd.DataFrame] = {}

    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_df[TARGET_COLUMN]
    X_validation = validation_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    for model_name, pipeline in models.items():
        if model_name == "random_forest_lightweight":
            sample_n = min(RF_SAMPLE_SIZE, len(train_df))
            sampled_train = train_df.sample(n=sample_n, random_state=RANDOM_STATE)
            X_fit = sampled_train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
            y_fit = sampled_train[TARGET_COLUMN]
        else:
            X_fit = X_train
            y_fit = y_train

        pipeline.fit(X_fit, y_fit)
        fitted_models[model_name] = pipeline

        validation_pred = pipeline.predict(X_validation)
        prediction_df = build_ml_prediction_frame(validation_df, model_name, "validation", validation_pred)
        validation_predictions[model_name] = prediction_df
        validation_rows.append(compute_metrics(prediction_df))

    validation_metrics = pd.DataFrame(validation_rows).sort_values(["wape", "mae", "rmse", "smape", "model_name"]).reset_index(drop=True)
    return validation_metrics, fitted_models, validation_predictions


def evaluate_best_model_on_test(
    best_model_name: str,
    fitted_models: dict[str, Pipeline],
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pipeline = fitted_models[best_model_name]
    X_test = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    test_pred = pipeline.predict(X_test)
    prediction_df = build_ml_prediction_frame(test_df, best_model_name, "test", test_pred)
    metrics_df = pd.DataFrame([compute_metrics(prediction_df)])
    return metrics_df, prediction_df


def build_same_hour_last_week_baseline_predictions(
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    prediction_frames = []
    for split_name, split_df in [("validation", validation_df), ("test", test_df)]:
        prediction_frames.append(
            build_ml_prediction_frame(
                split_df,
                "same_hour_last_week_baseline",
                split_name,
                split_df["lag_168h_pickup_count"].fillna(0.0).to_numpy(),
            )
        )
    return pd.concat(prediction_frames, ignore_index=True)


def load_baseline_metrics() -> pd.DataFrame:
    baseline_df = pd.read_csv(BASELINE_METRICS_PATH)
    return baseline_df[baseline_df["model_name"] == "same_hour_last_week_baseline"].copy()


def build_ml_vs_baseline_comparison(
    validation_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    best_model_name: str,
    baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    baseline_validation = baseline_metrics[baseline_metrics["split"] == "validation"].iloc[0]
    baseline_test = baseline_metrics[baseline_metrics["split"] == "test"].iloc[0]

    comparison_rows = []
    for row in validation_metrics.itertuples(index=False):
        comparison_rows.append(
            {
                "split": "validation",
                "model_name": row.model_name,
                "baseline_model_name": "same_hour_last_week_baseline",
                "model_wape": row.wape,
                "baseline_wape": baseline_validation["wape"],
                "wape_delta_vs_baseline": row.wape - baseline_validation["wape"],
                "model_mae": row.mae,
                "baseline_mae": baseline_validation["mae"],
                "selected_as_best_validation_model": row.model_name == best_model_name,
            }
        )

    best_test_row = test_metrics.iloc[0]
    comparison_rows.append(
        {
            "split": "test",
            "model_name": best_test_row["model_name"],
            "baseline_model_name": "same_hour_last_week_baseline",
            "model_wape": best_test_row["wape"],
            "baseline_wape": baseline_test["wape"],
            "wape_delta_vs_baseline": best_test_row["wape"] - baseline_test["wape"],
            "model_mae": best_test_row["mae"],
            "baseline_mae": baseline_test["mae"],
            "selected_as_best_validation_model": True,
        }
    )

    return pd.DataFrame(comparison_rows)


def build_quality_checks(train_df: pd.DataFrame, validation_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "check_name": "train_rows",
                "value": int(len(train_df)),
                "status": "info",
                "detail": "Number of train rows used for ML fitting.",
            },
            {
                "check_name": "validation_rows",
                "value": int(len(validation_df)),
                "status": "info",
                "detail": "Number of validation rows used for model selection.",
            },
            {
                "check_name": "test_rows",
                "value": int(len(test_df)),
                "status": "info",
                "detail": "Number of test rows used only after selecting the best validation model.",
            },
            {
                "check_name": "feature_policy",
                "value": "pass",
                "status": "pass",
                "detail": "Global aggregate leakage-risk features were excluded from ML model training. Only leakage-safe calendar, cyclical, lag, rolling, and categorical zone features were used.",
            },
            {
                "check_name": "negative_prediction_policy",
                "value": 0,
                "status": "pass",
                "detail": "All ML predictions are clipped at zero before evaluation.",
            },
        ]
    )


def summarize_best_model_errors(best_predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "ml_best_model_error_by_borough.csv": pd.concat(
            [summarize_error_by_group(frame, ["pickup_borough"]) for _, frame in best_predictions.groupby("split")],
            ignore_index=True,
        ),
        "ml_best_model_error_by_hour.csv": pd.concat(
            [summarize_error_by_group(frame, ["hour"]) for _, frame in best_predictions.groupby("split")],
            ignore_index=True,
        ),
        "ml_best_model_error_by_day_of_week.csv": pd.concat(
            [summarize_error_by_group(frame, ["day_of_week", "day_name"]) for _, frame in best_predictions.groupby("split")],
            ignore_index=True,
        ),
        "ml_best_model_error_by_demand_bucket.csv": pd.concat(
            [summarize_error_by_group(frame, ["demand_bucket"]) for _, frame in best_predictions.groupby("split")],
            ignore_index=True,
        ),
        "ml_best_model_error_by_zone.csv": pd.concat(
            [
                summarize_error_by_group(frame, ["PULocationID", "pickup_zone", "pickup_borough", "service_zone"])
                for _, frame in best_predictions.groupby("split")
            ],
            ignore_index=True,
        ),
    }


def build_segment_comparison_table(
    best_predictions: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split_name in ["validation", "test"]:
        best_split = best_predictions[best_predictions["split"] == split_name]
        baseline_split = baseline_predictions[baseline_predictions["split"] == split_name]

        best_summary = summarize_error_by_group(best_split, group_columns).rename(
            columns={
                "row_count": "best_ml_row_count",
                "actual_total": "best_ml_actual_total",
                "predicted_total": "best_ml_predicted_total",
                "mae": "best_ml_mae",
                "rmse": "best_ml_rmse",
                "wape": "best_ml_wape",
                "smape": "best_ml_smape",
            }
        )
        baseline_summary = summarize_error_by_group(baseline_split, group_columns).rename(
            columns={
                "row_count": "baseline_row_count",
                "actual_total": "baseline_actual_total",
                "predicted_total": "baseline_predicted_total",
                "mae": "baseline_mae",
                "rmse": "baseline_rmse",
                "wape": "baseline_wape",
                "smape": "baseline_smape",
            }
        )

        merged = best_summary.merge(
            baseline_summary,
            on=group_columns + ["split"],
            how="inner",
        )
        merged = merged.rename(
            columns={
                "model_name_x": "best_ml_model_name",
                "model_name_y": "baseline_model_name",
            }
        )
        merged["wape_delta"] = merged["best_ml_wape"] - merged["baseline_wape"]
        merged["wape_relative_improvement_pct"] = np.where(
            merged["baseline_wape"] == 0,
            0.0,
            (merged["baseline_wape"] - merged["best_ml_wape"]) / merged["baseline_wape"] * 100.0,
        )
        rows.append(merged)

    return pd.concat(rows, ignore_index=True)


def build_prediction_exports(best_predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    prediction_columns = [
        "datetime_hour",
        "PULocationID",
        "pickup_zone",
        "pickup_borough",
        "service_zone",
        "pickup_count",
        "prediction",
        "absolute_error",
        "squared_error",
        "split",
        "demand_bucket",
    ]
    return {
        "ml_best_model_predictions_validation.csv": best_predictions.loc[
            best_predictions["split"] == "validation", prediction_columns
        ].copy(),
        "ml_best_model_predictions_test.csv": best_predictions.loc[
            best_predictions["split"] == "test", prediction_columns
        ].copy(),
    }


def extract_random_forest_feature_importance(fitted_models: dict[str, Pipeline]) -> pd.DataFrame:
    rf_pipeline = fitted_models["random_forest_lightweight"]
    preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    model: RandomForestRegressor = rf_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame(
        {
            "model_name": "random_forest_lightweight",
            "feature_name": feature_names,
            "importance": model.feature_importances_,
            "interpretation_note": "Directional feature importance only; not causal.",
        }
    )
    return importance_df.sort_values("importance", ascending=False).reset_index(drop=True)


def save_best_model_artifacts(
    best_model_name: str,
    best_model_pipeline: Pipeline,
) -> None:
    joblib.dump(best_model_pipeline, BEST_MODEL_ARTIFACT_PATH)
    metadata = {
        "model_name": best_model_name,
        "target_column": TARGET_COLUMN,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "leakage_safe_features": LEAKAGE_SAFE_FEATURES,
        "excluded_leakage_risk_features": LEAKAGE_RISK_EXCLUDED_FEATURES,
        "artifact_path": str(BEST_MODEL_ARTIFACT_PATH),
        "warning": "This artifact expects a full feature payload including lag and rolling features.",
    }
    BEST_MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f7f5ef" />'
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def _write_svg(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def save_vertical_metric_chart(metrics_df: pd.DataFrame) -> None:
    chart_df = metrics_df[metrics_df["split"] == "validation"].copy()
    chart_df = chart_df.set_index("model_name").reindex(ML_MODEL_ORDER).reset_index()
    width = 1100
    height = 620
    left_margin = 90
    right_margin = 40
    top_margin = 80
    bottom_margin = 160
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    bar_slot = chart_width / max(len(chart_df), 1)
    bar_width = bar_slot * 0.62
    max_value = max(float(chart_df["wape"].max()), 1e-9)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{tick_value:.1%}</text>'
        )

    for idx, row in enumerate(chart_df.itertuples(index=False), start=0):
        x = left_margin + idx * bar_slot + (bar_slot - bar_width) / 2
        value = float(row.wape)
        bar_height = chart_height * (value / max_value)
        y = top_margin + chart_height - bar_height
        parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="#2f6690" rx="3" />')
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{top_margin + chart_height + 24}" text-anchor="end" transform="rotate(35 {x + bar_width / 2} {top_margin + chart_height + 24})" font-family="Arial" font-size="11" fill="#1f2933">{escape(str(row.model_name))}</text>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{value:.1%}</text>'
        )

    _write_svg(REPORTS_FIGURES_DIR / "ml_model_validation_wape.svg", _svg_canvas(width, height, "".join(parts), "Validation WAPE by ML Model"))


def save_ml_vs_baseline_chart(comparison_df: pd.DataFrame, best_model_name: str) -> None:
    chart_df = comparison_df[
        ((comparison_df["split"] == "validation") & (comparison_df["model_name"] == best_model_name))
        | (comparison_df["split"] == "test")
    ].copy()
    chart_df["label"] = chart_df["split"] + " - " + chart_df["model_name"]
    baseline_df = pd.DataFrame(
        {
            "label": ["validation - same_hour_last_week_baseline", "test - same_hour_last_week_baseline"],
            "wape": [
                chart_df.loc[chart_df["split"] == "validation", "baseline_wape"].iloc[0],
                chart_df.loc[chart_df["split"] == "test", "baseline_wape"].iloc[0],
            ],
            "color": ["#d1495b", "#d1495b"],
        }
    )
    model_df = pd.DataFrame(
        {
            "label": chart_df["label"].tolist(),
            "wape": chart_df["model_wape"].tolist(),
            "color": ["#2f6690", "#2f6690"],
        }
    )
    final_df = pd.concat([baseline_df.iloc[[0]], model_df.iloc[[0]], baseline_df.iloc[[1]], model_df.iloc[[1]]], ignore_index=True)

    width = 900
    height = 600
    left_margin = 90
    right_margin = 40
    top_margin = 80
    bottom_margin = 150
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    bar_slot = chart_width / max(len(final_df), 1)
    bar_width = bar_slot * 0.6
    max_value = max(float(final_df["wape"].max()), 1e-9)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{tick_value:.1%}</text>'
        )

    for idx, row in enumerate(final_df.itertuples(index=False), start=0):
        x = left_margin + idx * bar_slot + (bar_slot - bar_width) / 2
        value = float(row.wape)
        bar_height = chart_height * (value / max_value)
        y = top_margin + chart_height - bar_height
        parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{row.color}" rx="3" />')
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{top_margin + chart_height + 24}" text-anchor="end" transform="rotate(35 {x + bar_width / 2} {top_margin + chart_height + 24})" font-family="Arial" font-size="11" fill="#1f2933">{escape(str(row.label))}</text>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{value:.1%}</text>'
        )

    _write_svg(REPORTS_FIGURES_DIR / "best_ml_vs_baseline_wape.svg", _svg_canvas(width, height, "".join(parts), "Best ML Model vs Strongest Baseline WAPE"))


def save_horizontal_error_chart(df: pd.DataFrame, category_col: str, value_col: str, title: str, output_name: str) -> None:
    width = 1100
    height = max(500, 120 + len(df) * 24)
    left_margin = 320
    right_margin = 90
    top_margin = 70
    chart_width = width - left_margin - right_margin
    max_value = max(float(df[value_col].max()), 1e-9)

    parts = []
    for idx, row in enumerate(df.itertuples(index=False), start=0):
        y = top_margin + idx * 24
        label = escape(str(getattr(row, category_col)))
        value = float(getattr(row, value_col))
        bar_width = chart_width * (value / max_value)
        value_label = f"{value:.1%}" if value_col in {"wape", "smape"} else f"{value:.2f}"
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 14}" text-anchor="end" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>'
            f'<rect x="{left_margin}" y="{y}" width="{bar_width}" height="18" fill="#4a7c59" rx="3" />'
            f'<text x="{left_margin + bar_width + 8}" y="{y + 14}" font-family="Arial" font-size="11" fill="#1f2933">{value_label}</text>'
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


def save_feature_importance_chart(importance_df: pd.DataFrame) -> None:
    top_features = importance_df.head(20).copy().iloc[::-1]
    width = 1100
    height = max(520, 120 + len(top_features) * 24)
    left_margin = 430
    right_margin = 90
    top_margin = 70
    chart_width = width - left_margin - right_margin
    max_value = max(float(top_features["importance"].max()), 1e-9)

    parts = []
    for idx, row in enumerate(top_features.itertuples(index=False), start=0):
        y = top_margin + idx * 24
        label = escape(str(row.feature_name))
        value = float(row.importance)
        bar_width = chart_width * (value / max_value)
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 14}" text-anchor="end" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>'
            f'<rect x="{left_margin}" y="{y}" width="{bar_width}" height="18" fill="#bc6c25" rx="3" />'
            f'<text x="{left_margin + bar_width + 8}" y="{y + 14}" font-family="Arial" font-size="11" fill="#1f2933">{value:.4f}</text>'
        )

    _write_svg(REPORTS_FIGURES_DIR / "random_forest_feature_importance.svg", _svg_canvas(width, height, "".join(parts), "Random Forest Lightweight Feature Importance"))


def save_figures(
    validation_metrics: pd.DataFrame,
    comparison_df: pd.DataFrame,
    best_validation_model_name: str,
    best_predictions: pd.DataFrame,
    error_tables: dict[str, pd.DataFrame],
    importance_df: pd.DataFrame,
) -> None:
    save_vertical_metric_chart(validation_metrics)
    save_ml_vs_baseline_chart(comparison_df, best_validation_model_name)

    validation_hour_error = error_tables["ml_best_model_error_by_hour.csv"].query("split == 'validation'").sort_values("hour")
    validation_borough_error = error_tables["ml_best_model_error_by_borough.csv"].query("split == 'validation'").sort_values("wape", ascending=False)
    validation_bucket_error = error_tables["ml_best_model_error_by_demand_bucket.csv"].query("split == 'validation'").sort_values("wape", ascending=False)

    save_horizontal_error_chart(validation_hour_error, "hour", "wape", f"Validation WAPE by Hour ({best_validation_model_name})", "ml_validation_error_by_hour.svg")
    save_horizontal_error_chart(validation_borough_error, "pickup_borough", "wape", f"Validation WAPE by Borough ({best_validation_model_name})", "ml_validation_error_by_borough.svg")
    save_horizontal_error_chart(validation_bucket_error, "demand_bucket", "wape", f"Validation WAPE by Demand Bucket ({best_validation_model_name})", "ml_validation_error_by_demand_bucket.svg")

    validation_predictions = best_predictions[best_predictions["split"] == "validation"].copy()
    zone_totals = (
        validation_predictions.groupby(["PULocationID", "pickup_zone", "pickup_borough"], dropna=False)["pickup_count"]
        .sum()
        .reset_index()
    )
    high_demand_manhattan = str(
        zone_totals[zone_totals["pickup_borough"] == "Manhattan"]
        .sort_values("pickup_count", ascending=False)
        .iloc[0]["PULocationID"]
    )
    low_demand_outer = str(
        zone_totals[zone_totals["pickup_borough"].isin(["Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"])]
        .query("pickup_count > 0")
        .sort_values("pickup_count", ascending=True)
        .iloc[0]["PULocationID"]
    )

    high_zone_name = str(validation_predictions[validation_predictions["PULocationID"] == high_demand_manhattan]["pickup_zone"].iloc[0])
    low_zone_name = str(validation_predictions[validation_predictions["PULocationID"] == low_demand_outer]["pickup_zone"].iloc[0])

    save_time_series_chart(validation_predictions, high_demand_manhattan, f"High-Demand Manhattan Zone: {high_zone_name} ({best_validation_model_name})", "ml_high_demand_manhattan_zone_actual_vs_predicted.svg")
    save_time_series_chart(validation_predictions, low_demand_outer, f"Low-Demand Outer-Borough Zone: {low_zone_name} ({best_validation_model_name})", "ml_low_demand_outer_borough_zone_actual_vs_predicted.svg")
    save_feature_importance_chart(importance_df)


def run_ml_model_workflow() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    _ensure_output_dirs()
    raw_df = prepare_model_frame(load_feature_table())
    train_df, validation_df, test_df = split_feature_table(raw_df)

    models = define_models()
    validation_metrics, fitted_models, validation_predictions = evaluate_candidate_models(models, train_df, validation_df)
    best_validation_row = select_best_model(validation_metrics, "validation", metric="wape")
    best_validation_model_name = str(best_validation_row["model_name"])

    test_metrics, test_predictions = evaluate_best_model_on_test(best_validation_model_name, fitted_models, test_df)
    ml_model_metrics = pd.concat([validation_metrics, test_metrics], ignore_index=True)
    ml_model_metrics["selected_as_best_validation_model"] = ml_model_metrics["model_name"] == best_validation_model_name

    baseline_metrics = load_baseline_metrics()
    comparison_df = build_ml_vs_baseline_comparison(validation_metrics, test_metrics, best_validation_model_name, baseline_metrics)

    best_predictions = pd.concat([validation_predictions[best_validation_model_name], test_predictions], ignore_index=True)
    baseline_predictions = build_same_hour_last_week_baseline_predictions(validation_df, test_df)
    prediction_exports = build_prediction_exports(best_predictions)
    error_tables = summarize_best_model_errors(best_predictions)
    comparison_tables = {
        "ml_vs_baseline_by_borough.csv": build_segment_comparison_table(best_predictions, baseline_predictions, ["pickup_borough"]),
        "ml_vs_baseline_by_hour.csv": build_segment_comparison_table(best_predictions, baseline_predictions, ["hour"]),
        "ml_vs_baseline_by_demand_bucket.csv": build_segment_comparison_table(best_predictions, baseline_predictions, ["demand_bucket"]),
    }
    importance_df = extract_random_forest_feature_importance(fitted_models)
    quality_df = build_quality_checks(train_df, validation_df, test_df)
    save_best_model_artifacts(best_validation_model_name, fitted_models[best_validation_model_name])

    ml_model_metrics.to_csv(REPORTS_TABLES_DIR / "ml_model_metrics.csv", index=False)
    comparison_df.to_csv(REPORTS_TABLES_DIR / "ml_vs_baseline_comparison.csv", index=False)
    for output_name, prediction_df in prediction_exports.items():
        prediction_df.to_csv(REPORTS_TABLES_DIR / output_name, index=False)
    for output_name, error_df in error_tables.items():
        error_df.to_csv(REPORTS_TABLES_DIR / output_name, index=False)
    for output_name, comparison_table in comparison_tables.items():
        comparison_table.to_csv(REPORTS_TABLES_DIR / output_name, index=False)
    importance_df.to_csv(REPORTS_TABLES_DIR / "ml_feature_importance.csv", index=False)
    quality_df.to_csv(REPORTS_TABLES_DIR / "ml_quality_checks.csv", index=False)

    # Backward-compatible copies for earlier notebook/report references.
    error_tables["ml_best_model_error_by_borough.csv"].to_csv(REPORTS_TABLES_DIR / "ml_error_by_borough.csv", index=False)
    error_tables["ml_best_model_error_by_hour.csv"].to_csv(REPORTS_TABLES_DIR / "ml_error_by_hour.csv", index=False)
    error_tables["ml_best_model_error_by_demand_bucket.csv"].to_csv(REPORTS_TABLES_DIR / "ml_error_by_demand_bucket.csv", index=False)
    error_tables["ml_best_model_error_by_day_of_week.csv"].to_csv(REPORTS_TABLES_DIR / "ml_error_by_day_of_week.csv", index=False)

    save_figures(validation_metrics, comparison_df, best_validation_model_name, best_predictions, error_tables, importance_df)

    error_tables["ml_feature_importance.csv"] = importance_df
    error_tables["ml_quality_checks.csv"] = quality_df
    error_tables.update(prediction_exports)
    error_tables.update(comparison_tables)
    return ml_model_metrics, comparison_df, error_tables


def main() -> None:
    ml_metrics, comparison_df, _ = run_ml_model_workflow()
    print("ML demand forecasting completed.")
    print(f"Metrics saved to: {REPORTS_TABLES_DIR / 'ml_model_metrics.csv'}")
    print("\nValidation/Test metrics:")
    print(ml_metrics)
    print("\nML vs baseline comparison:")
    print(comparison_df)


if __name__ == "__main__":
    main()
