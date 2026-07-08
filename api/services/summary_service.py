from __future__ import annotations

import pandas as pd

from api.services.artifact_loader import load_csv


def _raw_trip_count() -> int | None:
    df = load_csv("raw_data_audit_summary.csv")
    if "rows" not in df.columns:
        return None
    return int(pd.to_numeric(df["rows"], errors="coerce").fillna(0).sum())


def _feature_table_rows() -> int | None:
    df = load_csv("demand_feature_summary.csv")
    if not {"check_name", "value"}.issubset(df.columns):
        return None
    match = df.loc[df["check_name"].astype(str) == "hourly_coverage_rows", "value"]
    if match.empty:
        return None
    return int(float(match.iloc[0]))


def _baseline_test_wape() -> float | None:
    df = load_csv("forecasting_baseline_metrics.csv")
    match = df.loc[
        (df["model_name"] == "same_hour_last_week_baseline") & (df["split"] == "test"),
        "wape",
    ]
    return float(match.iloc[0]) if not match.empty else None


def _best_ml_test_row() -> pd.Series | None:
    df = load_csv("ml_model_metrics.csv")
    match = df.loc[
        (df["split"] == "test")
        & (df["selected_as_best_validation_model"].astype(str) == "True")
    ].copy()
    if match.empty:
        return None
    match["wape"] = pd.to_numeric(match["wape"], errors="coerce")
    return match.sort_values("wape").iloc[0]


def _allocation_row(strategy_name: str, split: str = "test") -> pd.Series | None:
    df = load_csv("fleet_allocation_metrics.csv")
    match = df.loc[(df["strategy_name"] == strategy_name) & (df["split"] == split)]
    return None if match.empty else match.iloc[0]


def _route_cluster_labels() -> list[str]:
    df = load_csv("route_cluster_profiles.csv")
    if "suggested_cluster_label" not in df.columns:
        return []
    return [str(value) for value in df["suggested_cluster_label"].dropna().tolist()]


def get_metadata() -> dict:
    best_ml_row = _best_ml_test_row()
    return {
        "project_name": "RideIQ 2.0",
        "dataset_scope": "NYC TLC Yellow Taxi Jan-Mar 2024",
        "raw_trip_count": _raw_trip_count(),
        "feature_table_rows": _feature_table_rows(),
        "best_baseline": "same_hour_last_week_baseline",
        "best_ml_model": None if best_ml_row is None else str(best_ml_row["model_name"]),
        "route_cluster_labels": _route_cluster_labels(),
        "limitations_summary": [
            "TLC data does not include actual driver supply.",
            "Fleet allocation is simulated under an 85% supply assumption.",
            "Route clusters are descriptive, not causal.",
            "The predict endpoint requires lag and rolling features; it is not a raw live zone-hour predictor.",
        ],
    }


def get_executive_summary() -> dict:
    baseline_test_wape = _baseline_test_wape()
    best_ml_row = _best_ml_test_row()
    ml_test_wape = None if best_ml_row is None else float(best_ml_row["wape"])
    relative_improvement = None
    if baseline_test_wape not in (None, 0) and ml_test_wape is not None:
        relative_improvement = (baseline_test_wape - ml_test_wape) / baseline_test_wape * 100.0

    ml_alloc = _allocation_row("ml_forecast_allocation", split="test")
    lw_alloc = _allocation_row("last_week_allocation_baseline", split="test")
    unmet_reduction = None
    if ml_alloc is not None and lw_alloc is not None:
        unmet_reduction = int(float(lw_alloc["unmet_demand"]) - float(ml_alloc["unmet_demand"]))

    return {
        "raw_trip_count": _raw_trip_count(),
        "feature_table_rows": _feature_table_rows(),
        "baseline_test_wape": baseline_test_wape,
        "ml_test_wape": ml_test_wape,
        "relative_wape_improvement_pct": relative_improvement,
        "ml_allocation_service_rate": None if ml_alloc is None else float(ml_alloc["service_rate"]),
        "last_week_allocation_service_rate": None if lw_alloc is None else float(lw_alloc["service_rate"]),
        "unmet_demand_reduction": unmet_reduction,
        "route_cluster_labels": _route_cluster_labels(),
    }
