from __future__ import annotations

import streamlit as st

from utils import (
    bar_chart,
    data_table,
    debug_columns,
    format_int,
    load_csv,
    metric_card,
    render_page_header,
    safe_metric_lookup,
    to_numeric,
)


def render() -> None:
    render_page_header(
        "Route Intelligence",
        "Descriptive clustering of recurring pickup-dropoff patterns into interpretable route families."
    )
    st.write(
        "This view is about route behavior, not pricing claims. The goal is to summarize recurring movement patterns in a way operations teams can actually discuss."
    )

    profiles = to_numeric(
        load_csv("route_cluster_profiles.csv"),
        [
            "route_count",
            "total_trips",
            "avg_trip_count",
            "avg_distance",
            "avg_duration",
            "avg_speed_mph",
            "airport_route_share",
        ],
    )
    top_routes = to_numeric(
        load_csv("top_routes_by_cluster.csv"),
        ["trip_count", "avg_trip_distance", "avg_duration_minutes", "rank_within_cluster"],
    )
    summary = load_csv("route_intelligence_summary.csv")

    selected_k = safe_metric_lookup(
        summary,
        "selected_k",
        ["metric_name", "check_name", "name", "metric"],
        ["metric_value", "value"],
    )
    clusterable_routes = safe_metric_lookup(
        summary,
        "clusterable_route_count",
        ["metric_name", "check_name", "name", "metric"],
        ["metric_value", "value"],
    )

    c1, c2 = st.columns(2)
    with c1:
        metric_card(
            "Selected k",
            str(int(float(selected_k))) if selected_k is not None else "N/A",
        )
    with c2:
        metric_card(
            "Clusterable routes",
            format_int(clusterable_routes) if clusterable_routes is not None else "N/A",
        )

    bar_chart(profiles.sort_values("total_trips", ascending=False), "suggested_cluster_label", "total_trips", "Total trips by route cluster", horizontal=True)
    bar_chart(profiles.sort_values("avg_distance", ascending=False), "suggested_cluster_label", "avg_distance", "Average route distance by cluster", horizontal=True)

    if "suggested_cluster_label" in profiles.columns:
        cluster_choice = st.selectbox(
            "Top routes for cluster",
            profiles["suggested_cluster_label"].dropna().tolist(),
        )
        routes_view = top_routes.loc[top_routes.get("cluster_label") == cluster_choice]
        st.subheader("Top routes in selected cluster")
        business_columns = [
            "route_name",
            "trip_count",
            "avg_total_amount",
            "avg_trip_distance",
            "avg_duration_minutes",
            "pickup_borough",
            "dropoff_borough",
        ]
        available_business_columns = [
            column for column in business_columns if column in routes_view.columns
        ]
        if available_business_columns:
            data_table(routes_view[available_business_columns].head(15))
        else:
            data_table(routes_view.head(15))
        with st.expander("Show full route table", expanded=False):
            data_table(routes_view.head(15), height=360)
    else:
        st.warning("Route cluster labels are missing from route_cluster_profiles.csv.")

    st.markdown(
        "\n".join(
            [
                "- Airport-linked high-revenue routes capture a mix of JFK and LaGuardia traffic.",
                "- Downtown Manhattan urban connector routes capture dense recurring city travel.",
                "- Ultra-short high-volume Manhattan local routes capture short-hop local demand.",
                "- Route clusters are descriptive, not causal.",
            ]
        )
    )

    debug_columns("route_cluster_profiles.csv", profiles)
    debug_columns("top_routes_by_cluster.csv", top_routes)
    debug_columns("route_intelligence_summary.csv", summary)
