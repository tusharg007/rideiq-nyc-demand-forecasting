from __future__ import annotations

import streamlit as st

from utils import (
    debug_columns,
    format_int,
    format_pct,
    load_csv,
    metric_card,
    render_page_header,
    safe_metric_lookup,
    to_numeric,
)


def _safe_row_count(raw_audit_df):
    if "rows" not in raw_audit_df.columns:
        return None
    return to_numeric(raw_audit_df, ["rows"])["rows"].sum()


def _format_millions(value):
    if value is None:
        return "N/A"
    return f"{float(value) / 1_000_000:.2f}M"


def render() -> None:
    render_page_header(
        "Executive Summary",
        "A business-facing snapshot of demand, forecast accuracy, simulated allocation impact, and route behavior."
    )
    st.write(
        "This page is meant to answer the first recruiter question quickly: what was built, what improved, and why it matters."
    )

    raw_audit = load_csv("raw_data_audit_summary.csv")
    feature_summary = load_csv("demand_feature_summary.csv")
    baseline_metrics = to_numeric(load_csv("forecasting_baseline_metrics.csv"), ["wape"])
    ml_metrics = to_numeric(load_csv("ml_model_metrics.csv"), ["wape"])
    allocation_metrics = to_numeric(load_csv("fleet_allocation_metrics.csv"), ["service_rate", "unmet_demand"])
    route_profiles = load_csv("route_cluster_profiles.csv")

    raw_rows = _safe_row_count(raw_audit)
    feature_rows = safe_metric_lookup(
        feature_summary,
        "hourly_coverage_rows",
        ["check_name", "metric_name", "name", "metric"],
        ["value", "metric_value"],
    )

    baseline_test = baseline_metrics.loc[
        (baseline_metrics.get("model_name") == "same_hour_last_week_baseline")
        & (baseline_metrics.get("split") == "test")
    ]
    ml_test = ml_metrics.loc[
        (ml_metrics.get("split") == "test")
        & (ml_metrics.get("selected_as_best_validation_model").astype(str) == "True")
    ].sort_values("wape")
    ml_alloc = allocation_metrics.loc[
        (allocation_metrics.get("strategy_name") == "ml_forecast_allocation")
        & (allocation_metrics.get("split") == "test")
    ]
    lw_alloc = allocation_metrics.loc[
        (allocation_metrics.get("strategy_name") == "last_week_allocation_baseline")
        & (allocation_metrics.get("split") == "test")
    ]

    baseline_wape = baseline_test["wape"].iloc[0] if not baseline_test.empty else None
    ml_wape = ml_test["wape"].iloc[0] if not ml_test.empty else None
    relative_improvement = (
        (baseline_wape - ml_wape) / baseline_wape
        if baseline_wape not in (None, 0) and ml_wape is not None
        else None
    )
    ml_service_rate = ml_alloc["service_rate"].iloc[0] if not ml_alloc.empty else None
    lw_service_rate = lw_alloc["service_rate"].iloc[0] if not lw_alloc.empty else None
    unmet_reduction = (
        lw_alloc["unmet_demand"].iloc[0] - ml_alloc["unmet_demand"].iloc[0]
        if not ml_alloc.empty and not lw_alloc.empty
        else None
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Raw dataset", f"{_format_millions(raw_rows)} trips")
        metric_card("Feature table", f"{format_int(feature_rows)} zone-hours")
    with col2:
        metric_card("Baseline test WAPE", format_pct(baseline_wape))
        metric_card("ML test WAPE", format_pct(ml_wape))
    with col3:
        metric_card("ML relative WAPE improvement", format_pct(relative_improvement))
        metric_card("ML allocation service rate", format_pct(ml_service_rate))
    with col4:
        metric_card("Last-week allocation service rate", format_pct(lw_service_rate))
        metric_card(
            "Unmet demand reduction",
            f"{format_int(unmet_reduction)} pickups" if unmet_reduction is not None else "N/A",
        )

    st.subheader("Route cluster summary")
    if "suggested_cluster_label" in route_profiles.columns:
        for label in route_profiles["suggested_cluster_label"].dropna().tolist():
            st.markdown(f"- {label}")
    else:
        st.warning("Route cluster labels were not found in route_cluster_profiles.csv.")

    st.markdown(
        "\n".join(
            [
                "- Raw dataset: about 9.55M NYC yellow taxi trips from Jan-Mar 2024.",
                "- Strongest baseline: same-hour-last-week baseline.",
                "- Best ML model: random_forest_lightweight, selected on validation WAPE.",
                "- Fleet allocation gains are simulated under an 85% driver-supply assumption.",
                "- Route clusters are descriptive summaries, not causal route categories.",
            ]
        )
    )

    debug_columns("raw_data_audit_summary.csv", raw_audit)
    debug_columns("demand_feature_summary.csv", feature_summary)
