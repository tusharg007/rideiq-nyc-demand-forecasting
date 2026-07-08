from __future__ import annotations

import streamlit as st

from utils import (
    bar_chart,
    data_table,
    debug_columns,
    format_pct,
    load_csv,
    metric_card,
    render_page_header,
    to_numeric,
)


def render() -> None:
    render_page_header(
        "Forecasting Performance",
        "Saved validation and test metrics comparing historical baselines with lightweight machine-learning models."
    )
    st.write(
        "The emphasis here is benchmark honesty. The dashboard highlights whether ML actually adds value beyond strong temporal heuristics."
    )

    baseline_metrics = to_numeric(load_csv("forecasting_baseline_metrics.csv"), ["wape", "mae", "rmse", "smape"])
    ml_metrics = to_numeric(load_csv("ml_model_metrics.csv"), ["wape", "mae", "rmse", "smape"])
    comparison = to_numeric(load_csv("ml_vs_baseline_comparison.csv"), ["model_wape", "baseline_wape", "relative_wape_improvement_pct"])

    split = st.selectbox("Select split", ["validation", "test"], index=0)
    baseline_split = baseline_metrics.loc[baseline_metrics.get("split") == split]
    ml_split = ml_metrics.loc[ml_metrics.get("split") == split]

    left, right = st.columns(2)
    with left:
        bar_chart(
            baseline_split.sort_values("wape", ascending=True),
            "model_name",
            "wape",
            f"Baseline WAPE comparison ({split})",
            horizontal=True,
        )
    with right:
        bar_chart(
            ml_split.sort_values("wape", ascending=True),
            "model_name",
            "wape",
            f"ML WAPE comparison ({split})",
            horizontal=True,
        )

    best_validation = ml_metrics.loc[
        (ml_metrics.get("split") == "validation")
        & (ml_metrics.get("selected_as_best_validation_model").astype(str) == "True")
    ].sort_values("wape")
    best_test = ml_metrics.loc[
        (ml_metrics.get("split") == "test")
        & (ml_metrics.get("selected_as_best_validation_model").astype(str) == "True")
    ].sort_values("wape")

    col1, col2 = st.columns(2)
    with col1:
        metric_card(
            "Best validation model",
            best_validation["model_name"].iloc[0] if not best_validation.empty else "N/A",
            "Selected using validation WAPE, not test performance.",
        )
    with col2:
        metric_card(
            "Selected model test WAPE",
            format_pct(best_test["wape"].iloc[0] if not best_test.empty else None),
            "Held-out test performance of the best validation model.",
        )

    st.subheader("ML vs strongest baseline")
    data_table(comparison.loc[comparison.get("split") == split])
    st.markdown(
        "The dashboard keeps this comparison honest: ML matters only because it beats a strong same-hour-last-week benchmark."
    )

    debug_columns("forecasting_baseline_metrics.csv", baseline_metrics)
    debug_columns("ml_model_metrics.csv", ml_metrics)
    debug_columns("ml_vs_baseline_comparison.csv", comparison)
