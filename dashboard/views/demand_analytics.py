from __future__ import annotations

import streamlit as st

from utils import (
    bar_chart,
    data_table,
    debug_columns,
    load_csv,
    render_page_header,
    to_numeric,
)


def render() -> None:
    render_page_header(
        "Demand Analytics",
        "Where demand concentrates, when it peaks, and which pickup zones drive the observed trip volume."
    )
    st.write(
        "This section stays close to business questions rather than generic EDA: concentration, timing, and operational hotspots."
    )

    demand_by_borough = to_numeric(load_csv("demand_by_borough.csv"), ["trip_count", "share_of_trips"])
    demand_by_hour = to_numeric(load_csv("demand_by_hour.csv"), ["pickup_hour", "trip_count"])
    demand_by_zone = to_numeric(load_csv("demand_by_zone.csv"), ["trip_count", "share_of_trips"])
    demand_by_day = to_numeric(load_csv("demand_by_day_of_week.csv"), ["trip_count", "share_of_trips"])

    left, right = st.columns(2)
    with left:
        bar_chart(demand_by_borough, "pickup_borough", "trip_count", "Demand by borough")
    with right:
        hour_col = "pickup_hour" if "pickup_hour" in demand_by_hour.columns else "hour"
        bar_chart(demand_by_hour, hour_col, "trip_count", "Demand by hour")

    zone_label_col = "pickup_zone_label" if "pickup_zone_label" in demand_by_zone.columns else "pickup_zone"
    top_zones = demand_by_zone.sort_values("trip_count", ascending=False).head(15) if "trip_count" in demand_by_zone.columns else demand_by_zone
    bar_chart(top_zones, zone_label_col, "trip_count", "Top pickup zones", horizontal=True)

    day_col = "pickup_day_of_week" if "pickup_day_of_week" in demand_by_day.columns else "day_name"
    bar_chart(demand_by_day, day_col, "trip_count", "Weekday and weekend pattern")

    st.subheader("Zone preview")
    data_table(top_zones.head(15))
    debug_columns("demand_by_borough.csv", demand_by_borough)
    debug_columns("demand_by_hour.csv", demand_by_hour)
    debug_columns("demand_by_zone.csv", demand_by_zone)
    debug_columns("demand_by_day_of_week.csv", demand_by_day)
