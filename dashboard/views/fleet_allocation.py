from __future__ import annotations

import streamlit as st

from utils import (
    bar_chart,
    data_table,
    debug_columns,
    format_pct,
    load_csv,
    render_page_header,
    to_numeric,
)


def render() -> None:
    render_page_header(
        "Fleet Allocation",
        "A simulated decision layer showing how saved forecasts can support driver positioning under limited supply."
    )
    st.write(
        "Forecasting is only part of the story. This view asks whether better predictions translate into better operational tradeoffs."
    )

    metrics_df = to_numeric(load_csv("fleet_allocation_metrics.csv"), ["service_rate", "unmet_demand_rate", "idle_driver_rate", "unmet_demand"])
    by_hour_df = to_numeric(load_csv("fleet_allocation_by_hour.csv"), ["hour", "service_rate", "unmet_demand_rate", "idle_driver_rate"])
    by_borough_df = to_numeric(load_csv("fleet_allocation_by_borough.csv"), ["service_rate", "unmet_demand_rate", "idle_driver_rate", "unmet_demand"])

    split = st.selectbox("Allocation split", ["test", "validation"], index=0)
    metrics_split = metrics_df.loc[metrics_df.get("split") == split]
    hour_split = by_hour_df.loc[by_hour_df.get("split") == split]
    borough_split = by_borough_df.loc[by_borough_df.get("split") == split]

    metric_name = st.radio(
        "Metric",
        ["service_rate", "unmet_demand_rate", "idle_driver_rate"],
        horizontal=True,
    )
    bar_chart(metrics_split.sort_values(metric_name, ascending=False), "strategy_name", metric_name, f"{metric_name.replace('_', ' ').title()} by strategy ({split})")
    bar_chart(
        hour_split.loc[hour_split.get("strategy_name") == "ml_forecast_allocation"].sort_values("hour"),
        "hour",
        "service_rate",
        f"ML allocation service rate by hour ({split})",
    )
    bar_chart(
        borough_split.loc[borough_split.get("strategy_name") == "ml_forecast_allocation"].sort_values("unmet_demand", ascending=False),
        "pickup_borough",
        "unmet_demand",
        f"ML allocation unmet demand by borough ({split})",
    )

    ml_row = metrics_split.loc[metrics_split.get("strategy_name") == "ml_forecast_allocation"]
    lw_row = metrics_split.loc[metrics_split.get("strategy_name") == "last_week_allocation_baseline"]
    summary_cols = st.columns(2)
    with summary_cols[0]:
        if not ml_row.empty:
            from utils import metric_card
            metric_card("ML allocation service rate", format_pct(ml_row["service_rate"].iloc[0]))
    with summary_cols[1]:
        if not lw_row.empty:
            from utils import metric_card
            metric_card("Last-week allocation service rate", format_pct(lw_row["service_rate"].iloc[0]))
    st.warning(
        "Driver supply is simulated at 85% of actual demand because TLC data does not provide observed available driver supply."
    )

    st.subheader("Allocation metrics table")
    data_table(metrics_split)
    debug_columns("fleet_allocation_metrics.csv", metrics_df)
    debug_columns("fleet_allocation_by_hour.csv", by_hour_df)
    debug_columns("fleet_allocation_by_borough.csv", by_borough_df)
