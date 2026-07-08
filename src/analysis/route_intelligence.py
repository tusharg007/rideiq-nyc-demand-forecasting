"""Route intelligence and geospatial route clustering for RideIQ 2.0."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.append(str(PROJECT_ROOT_FALLBACK))

try:
    from ..data.load_data import PROJECT_ROOT, load_taxi_zone_lookup, load_yellow_taxi_month
except ImportError:
    from src.data.load_data import PROJECT_ROOT, load_taxi_zone_lookup, load_yellow_taxi_month


REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "route_intelligence"
MONTHS = ["2024-01", "2024-02", "2024-03"]
PROJECT_PERIOD_START = pd.Timestamp("2024-01-01 00:00:00")
PROJECT_PERIOD_END = pd.Timestamp("2024-04-01 00:00:00")
MIN_ROUTE_TRIPS_FOR_CLUSTERING = 100
RANDOM_STATE = 42
TOP_ROUTES_PER_CLUSTER = 10
TRIP_DISTANCE_MIN = 0.0
TRIP_DISTANCE_MAX = 100.0
DURATION_MINUTES_MIN = 1.0
DURATION_MINUTES_MAX = 180.0
TRIP_SPEED_MPH_MIN = 1.0
TRIP_SPEED_MPH_MAX = 80.0
TRIP_FARE_PER_MILE_MIN = 0.5
TRIP_FARE_PER_MILE_MAX = 100.0
ROUTE_AVG_DISTANCE_MAX = 75.0
ROUTE_AVG_SPEED_MAX = 70.0
ROUTE_FARE_PER_MILE_MIN = 0.5
ROUTE_FARE_PER_MILE_MAX = 100.0
ROUTE_AVG_DURATION_MIN = 1.0
ROUTE_AVG_DURATION_MAX = 180.0

TRIP_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount",
]

CLUSTER_FEATURES = [
    "trip_count",
    "avg_total_amount",
    "avg_trip_distance",
    "avg_duration_minutes",
    "duration_std_minutes",
    "avg_speed_mph",
    "fare_per_mile",
    "revenue_per_minute",
    "weekend_trip_share",
    "night_trip_share",
    "airport_route_flag",
    "same_borough_flag",
]

SUMMARY_OUTPUTS = [
    "route_intelligence_summary.csv",
    "route_cluster_profiles.csv",
    "top_routes_by_cluster.csv",
    "route_cluster_assignments.csv",
]
UNKNOWN_ZONE_TEXT = {"", "Unknown", "N/A"}
NON_GEOCODED_ZONE_NAMES = {"Unknown", "N/A", "Outside of NYC"}


def _ensure_output_dirs() -> None:
    REPORTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_trip_data() -> pd.DataFrame:
    monthly_frames = [load_yellow_taxi_month(month, columns=TRIP_COLUMNS) for month in MONTHS]
    output = pd.concat(monthly_frames, ignore_index=True)
    output["tpep_pickup_datetime"] = pd.to_datetime(output["tpep_pickup_datetime"])
    output["tpep_dropoff_datetime"] = pd.to_datetime(output["tpep_dropoff_datetime"])
    output["PULocationID"] = output["PULocationID"].astype(str)
    output["DOLocationID"] = output["DOLocationID"].astype(str)
    return output


def clean_route_trip_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    cleaning_stats = {
        "raw_rows": int(len(df)),
    }

    output = df.drop_duplicates().copy()
    cleaning_stats["after_duplicate_removal"] = int(len(output))

    valid_timestamp_mask = (
        output["tpep_pickup_datetime"].notna()
        & output["tpep_dropoff_datetime"].notna()
        & (output["tpep_dropoff_datetime"] > output["tpep_pickup_datetime"])
    )
    output = output[valid_timestamp_mask].copy()
    cleaning_stats["after_timestamp_validation"] = int(len(output))

    in_period_mask = (
        (output["tpep_pickup_datetime"] >= PROJECT_PERIOD_START)
        & (output["tpep_pickup_datetime"] < PROJECT_PERIOD_END)
        & (output["tpep_dropoff_datetime"] >= PROJECT_PERIOD_START)
        & (output["tpep_dropoff_datetime"] < PROJECT_PERIOD_END)
    )
    output = output[in_period_mask].copy()
    cleaning_stats["after_period_filter"] = int(len(output))

    output["duration_minutes"] = (
        output["tpep_dropoff_datetime"] - output["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0

    output["pickup_hour"] = output["tpep_pickup_datetime"].dt.hour
    output["day_of_week"] = output["tpep_pickup_datetime"].dt.dayofweek
    output["is_weekend"] = output["day_of_week"] >= 5
    output["is_night"] = output["pickup_hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])
    output["trip_speed_mph"] = output["trip_distance"] / (output["duration_minutes"] / 60.0)
    output["trip_fare_per_mile"] = output["fare_amount"] / output["trip_distance"]

    cleaning_stats["rows_before_route_metric_filters"] = int(len(output))

    valid_metric_mask = (
        (output["trip_distance"] > TRIP_DISTANCE_MIN)
        & (output["trip_distance"] <= TRIP_DISTANCE_MAX)
        & (output["fare_amount"] > 0)
        & (output["total_amount"] > 0)
        & (output["duration_minutes"] > DURATION_MINUTES_MIN)
        & (output["duration_minutes"] <= DURATION_MINUTES_MAX)
        & (output["trip_speed_mph"] >= TRIP_SPEED_MPH_MIN)
        & (output["trip_speed_mph"] <= TRIP_SPEED_MPH_MAX)
        & (output["trip_fare_per_mile"] >= TRIP_FARE_PER_MILE_MIN)
        & (output["trip_fare_per_mile"] <= TRIP_FARE_PER_MILE_MAX)
    )
    output = output[valid_metric_mask].copy()
    cleaning_stats["rows_after_route_metric_filters"] = int(len(output))
    cleaning_stats["rows_removed_by_route_metric_filters"] = (
        cleaning_stats["rows_before_route_metric_filters"] - cleaning_stats["rows_after_route_metric_filters"]
    )
    return output, cleaning_stats


def enrich_with_zone_metadata(df: pd.DataFrame) -> pd.DataFrame:
    zone_lookup = load_taxi_zone_lookup().rename(
        columns={
            "LocationID": "zone_location_id",
            "Borough": "zone_borough",
            "Zone": "zone_name",
            "service_zone": "zone_service_zone",
        }
    )
    zone_lookup["zone_location_id"] = zone_lookup["zone_location_id"].astype(str)

    pickup_lookup = zone_lookup.rename(
        columns={
            "zone_location_id": "PULocationID",
            "zone_borough": "pickup_borough",
            "zone_name": "pickup_zone",
            "zone_service_zone": "pickup_service_zone",
        }
    )
    dropoff_lookup = zone_lookup.rename(
        columns={
            "zone_location_id": "DOLocationID",
            "zone_borough": "dropoff_borough",
            "zone_name": "dropoff_zone",
            "zone_service_zone": "dropoff_service_zone",
        }
    )

    output = df.merge(pickup_lookup, on="PULocationID", how="left")
    output = output.merge(dropoff_lookup, on="DOLocationID", how="left")
    output["pickup_borough"] = output["pickup_borough"].fillna("Unknown")
    output["dropoff_borough"] = output["dropoff_borough"].fillna("Unknown")
    output["pickup_zone"] = output["pickup_zone"].fillna("Unknown")
    output["dropoff_zone"] = output["dropoff_zone"].fillna("Unknown")
    output["pickup_service_zone"] = output["pickup_service_zone"].fillna("Unknown")
    output["dropoff_service_zone"] = output["dropoff_service_zone"].fillna("Unknown")
    return output


def add_route_flags(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    airport_mask = (
        output["pickup_service_zone"].astype(str).str.contains("Airport", case=False, na=False)
        | output["dropoff_service_zone"].astype(str).str.contains("Airport", case=False, na=False)
        | output["pickup_zone"].astype(str).str.contains("Airport", case=False, na=False)
        | output["dropoff_zone"].astype(str).str.contains("Airport", case=False, na=False)
        | output["pickup_borough"].eq("EWR")
        | output["dropoff_borough"].eq("EWR")
    )
    output["airport_route_flag"] = airport_mask.astype(int)
    output["same_borough_flag"] = (output["pickup_borough"] == output["dropoff_borough"]).astype(int)
    output["manhattan_route_flag"] = (
        output["pickup_borough"].eq("Manhattan") | output["dropoff_borough"].eq("Manhattan")
    ).astype(int)
    output["route_name"] = output["pickup_zone"] + " -> " + output["dropoff_zone"]
    return output


def aggregate_routes(df: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "PULocationID",
        "DOLocationID",
        "pickup_zone",
        "dropoff_zone",
        "pickup_borough",
        "dropoff_borough",
        "route_name",
        "airport_route_flag",
        "same_borough_flag",
        "manhattan_route_flag",
    ]
    groupby_kwargs = {"dropna": False, "sort": False}

    grouped = (
        df.groupby(group_columns, **groupby_kwargs)
        .agg(
            trip_count=("route_name", "size"),
            total_revenue=("total_amount", "sum"),
            avg_total_amount=("total_amount", "mean"),
            avg_fare_amount=("fare_amount", "mean"),
            avg_trip_distance=("trip_distance", "mean"),
            avg_duration_minutes=("duration_minutes", "mean"),
            duration_std_minutes=("duration_minutes", "std"),
            total_trip_distance=("trip_distance", "sum"),
            total_fare_amount=("fare_amount", "sum"),
            total_duration_minutes=("duration_minutes", "sum"),
            weekend_trip_share=("is_weekend", "mean"),
            night_trip_share=("is_night", "mean"),
        )
        .reset_index()
    )
    median_duration = (
        df.groupby(group_columns, **groupby_kwargs)["duration_minutes"]
        .median()
        .rename("median_duration_minutes")
        .reset_index()
    )
    grouped = grouped.merge(median_duration, on=group_columns, how="left")

    grouped["duration_std_minutes"] = grouped["duration_std_minutes"].fillna(0.0)
    grouped["avg_speed_mph"] = np.where(
        grouped["avg_duration_minutes"] <= 0,
        0.0,
        grouped["avg_trip_distance"] / (grouped["avg_duration_minutes"] / 60.0),
    )
    grouped["fare_per_mile"] = np.where(
        grouped["total_trip_distance"] <= 0,
        0.0,
        grouped["total_fare_amount"] / grouped["total_trip_distance"],
    )
    grouped["revenue_per_minute"] = np.where(
        grouped["total_duration_minutes"] <= 0,
        0.0,
        grouped["total_revenue"] / grouped["total_duration_minutes"],
    )
    grouped = grouped.rename(
        columns={
            "PULocationID": "pickup_location_id",
            "DOLocationID": "dropoff_location_id",
        }
    )
    return grouped.drop(columns=["total_trip_distance", "total_fare_amount", "total_duration_minutes"])


def apply_route_sanity_filters(route_df: pd.DataFrame) -> pd.DataFrame:
    output = route_df.copy()
    sanity_mask = (
        (output["avg_trip_distance"] <= ROUTE_AVG_DISTANCE_MAX)
        & (output["avg_speed_mph"] <= ROUTE_AVG_SPEED_MAX)
        & (output["fare_per_mile"] >= ROUTE_FARE_PER_MILE_MIN)
        & (output["fare_per_mile"] <= ROUTE_FARE_PER_MILE_MAX)
        & (output["avg_duration_minutes"] >= ROUTE_AVG_DURATION_MIN)
        & (output["avg_duration_minutes"] <= ROUTE_AVG_DURATION_MAX)
    )
    return output[sanity_mask].copy()


def build_non_geocoded_location_ids() -> set[str]:
    zone_lookup = load_taxi_zone_lookup().copy()
    zone_lookup["LocationID"] = zone_lookup["LocationID"].astype(str)
    zone_lookup["Borough"] = zone_lookup["Borough"].fillna("").astype(str).str.strip()
    zone_lookup["Zone"] = zone_lookup["Zone"].fillna("").astype(str).str.strip()
    zone_lookup["service_zone"] = zone_lookup["service_zone"].fillna("").astype(str).str.strip()

    non_geocoded_mask = (
        zone_lookup["Borough"].isin(UNKNOWN_ZONE_TEXT)
        | zone_lookup["Zone"].isin(NON_GEOCODED_ZONE_NAMES)
        | zone_lookup["service_zone"].isin(UNKNOWN_ZONE_TEXT)
    )
    return set(zone_lookup.loc[non_geocoded_mask, "LocationID"].tolist())


def exclude_unknown_routes_from_clustering(route_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    output = route_df.copy()
    non_geocoded_ids = build_non_geocoded_location_ids()

    for column in ["pickup_zone", "dropoff_zone", "pickup_borough", "dropoff_borough"]:
        output[column] = output[column].fillna("").astype(str).str.strip()

    known_text_mask = (
        ~output["pickup_zone"].isin(UNKNOWN_ZONE_TEXT)
        & ~output["dropoff_zone"].isin(UNKNOWN_ZONE_TEXT)
        & ~output["pickup_borough"].isin(UNKNOWN_ZONE_TEXT)
        & ~output["dropoff_borough"].isin(UNKNOWN_ZONE_TEXT)
    )
    known_geo_mask = (
        ~output["pickup_zone"].isin(NON_GEOCODED_ZONE_NAMES)
        & ~output["dropoff_zone"].isin(NON_GEOCODED_ZONE_NAMES)
        & ~output["pickup_location_id"].astype(str).isin(non_geocoded_ids)
        & ~output["dropoff_location_id"].astype(str).isin(non_geocoded_ids)
    )

    filtered_df = output[known_text_mask & known_geo_mask].copy()
    stats = {
        "routes_removed_due_to_unknown_zone": int(len(output) - len(filtered_df)),
        "routes_after_unknown_zone_filter": int(len(filtered_df)),
    }
    return filtered_df, stats


def evaluate_candidate_k(route_df: pd.DataFrame) -> pd.DataFrame:
    feature_matrix = route_df[CLUSTER_FEATURES].copy()
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_matrix)

    rows = []
    for k in range(3, 9):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(scaled_features)
        score = silhouette_score(scaled_features, labels)
        rows.append({"summary_type": "kmeans_candidate", "metric_name": f"silhouette_k_{k}", "metric_value": score})
    return pd.DataFrame(rows), scaled_features


def choose_cluster_count(candidate_scores: pd.DataFrame) -> int:
    best_row = candidate_scores.sort_values(["metric_value", "metric_name"], ascending=[False, True]).iloc[0]
    return int(str(best_row["metric_name"]).split("_")[-1])


def cluster_routes(route_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cluster_df = route_df[route_df["trip_count"] >= MIN_ROUTE_TRIPS_FOR_CLUSTERING].copy()
    candidate_scores, scaled_features = evaluate_candidate_k(cluster_df)
    selected_k = choose_cluster_count(candidate_scores)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(cluster_df[CLUSTER_FEATURES])
    kmeans = KMeans(n_clusters=selected_k, random_state=RANDOM_STATE, n_init=20)
    cluster_df["cluster_id"] = kmeans.fit_predict(scaled_features)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_projection = pca.fit_transform(scaled_features)
    cluster_df["pca_component_1"] = pca_projection[:, 0]
    cluster_df["pca_component_2"] = pca_projection[:, 1]

    summary_rows = pd.concat(
        [
            candidate_scores,
            pd.DataFrame(
                [
                    {"summary_type": "clustering_choice", "metric_name": "minimum_trip_threshold", "metric_value": MIN_ROUTE_TRIPS_FOR_CLUSTERING},
                    {"summary_type": "clustering_choice", "metric_name": "selected_k", "metric_value": selected_k},
                    {"summary_type": "clustering_choice", "metric_name": "clusterable_route_count", "metric_value": int(len(cluster_df))},
                    {"summary_type": "clustering_choice", "metric_name": "pca_explained_variance_component_1", "metric_value": float(pca.explained_variance_ratio_[0])},
                    {"summary_type": "clustering_choice", "metric_name": "pca_explained_variance_component_2", "metric_value": float(pca.explained_variance_ratio_[1])},
                ]
            ),
        ],
        ignore_index=True,
    )
    return cluster_df, summary_rows, pd.DataFrame(kmeans.cluster_centers_, columns=CLUSTER_FEATURES)


def build_cluster_label(row: pd.Series, profile_df: pd.DataFrame) -> str:
    if row["airport_route_share"] >= 0.85 and row["avg_distance"] >= 13:
        return "Airport-linked high-revenue routes"
    if row["airport_route_share"] >= 0.85:
        return "LaGuardia-linked airport routes"
    if row["same_borough_share"] >= 0.99 and row["avg_distance"] <= 2.0 and row["avg_trip_count"] >= 3000:
        return "Ultra-short high-volume Manhattan local routes"
    if row["same_borough_share"] >= 0.95 and row["avg_distance"] <= 4.5 and row["manhattan_route_share"] >= 0.9:
        return "Medium-distance Manhattan cross-town routes"
    if row["same_borough_share"] >= 0.6 and row["manhattan_route_share"] >= 0.9:
        return "Downtown Manhattan urban connector routes"
    if row["same_borough_share"] < 0.2 and row["manhattan_route_share"] >= 0.9:
        return "Queens-Manhattan connector routes"
    return "Mixed urban connector routes"


def build_cluster_profiles(cluster_df: pd.DataFrame) -> pd.DataFrame:
    profile_df = (
        cluster_df.groupby("cluster_id", dropna=False)
        .agg(
            route_count=("route_name", "size"),
            total_trips=("trip_count", "sum"),
            total_revenue=("total_revenue", "sum"),
            avg_trip_count=("trip_count", "mean"),
            avg_distance=("avg_trip_distance", "mean"),
            avg_duration=("avg_duration_minutes", "mean"),
            avg_duration_std=("duration_std_minutes", "mean"),
            avg_fare_per_mile=("fare_per_mile", "mean"),
            avg_speed_mph=("avg_speed_mph", "mean"),
            airport_route_share=("airport_route_flag", "mean"),
            same_borough_share=("same_borough_flag", "mean"),
            manhattan_route_share=("manhattan_route_flag", "mean"),
        )
        .reset_index()
    )
    profile_df["suggested_cluster_label"] = profile_df.apply(build_cluster_label, axis=1, profile_df=profile_df)
    return profile_df


def build_top_routes_by_cluster(cluster_df: pd.DataFrame, cluster_profiles: pd.DataFrame) -> pd.DataFrame:
    label_map = cluster_profiles.set_index("cluster_id")["suggested_cluster_label"].to_dict()
    rows = []
    for cluster_id, frame in cluster_df.groupby("cluster_id", sort=True):
        top_frame = frame.sort_values(["trip_count", "total_revenue"], ascending=[False, False]).head(TOP_ROUTES_PER_CLUSTER)
        rows.append(
            top_frame.assign(
                cluster_label=label_map.get(cluster_id, f"Cluster {cluster_id}"),
                rank_within_cluster=range(1, len(top_frame) + 1),
            )
        )
    return pd.concat(rows, ignore_index=True)


def build_route_intelligence_summary(
    cleaning_stats: dict[str, int],
    route_df_before_unknown_filter: pd.DataFrame,
    route_df_for_clustering: pd.DataFrame,
    unknown_route_stats: dict[str, int],
    cluster_summary: pd.DataFrame,
) -> pd.DataFrame:
    summary_rows = [
        {"summary_type": "data_volume", "metric_name": "raw_rows", "metric_value": cleaning_stats["raw_rows"]},
        {"summary_type": "data_volume", "metric_name": "after_duplicate_removal", "metric_value": cleaning_stats["after_duplicate_removal"]},
        {"summary_type": "data_volume", "metric_name": "after_timestamp_validation", "metric_value": cleaning_stats["after_timestamp_validation"]},
        {"summary_type": "data_volume", "metric_name": "after_period_filter", "metric_value": cleaning_stats["after_period_filter"]},
        {"summary_type": "data_volume", "metric_name": "rows_before_route_metric_filters", "metric_value": cleaning_stats["rows_before_route_metric_filters"]},
        {"summary_type": "data_volume", "metric_name": "rows_after_route_metric_filters", "metric_value": cleaning_stats["rows_after_route_metric_filters"]},
        {"summary_type": "data_volume", "metric_name": "rows_removed_by_route_metric_filters", "metric_value": cleaning_stats["rows_removed_by_route_metric_filters"]},
        {"summary_type": "route_aggregation", "metric_name": "route_count_before_threshold", "metric_value": int(len(route_df_before_unknown_filter))},
        {"summary_type": "route_aggregation", "metric_name": "routes_removed_due_to_unknown_zone", "metric_value": unknown_route_stats["routes_removed_due_to_unknown_zone"]},
        {"summary_type": "route_aggregation", "metric_name": "routes_after_unknown_zone_filter", "metric_value": unknown_route_stats["routes_after_unknown_zone_filter"]},
        {"summary_type": "route_aggregation", "metric_name": "route_count_after_threshold", "metric_value": int((route_df_for_clustering["trip_count"] >= MIN_ROUTE_TRIPS_FOR_CLUSTERING).sum())},
        {"summary_type": "route_aggregation", "metric_name": "minimum_trip_threshold_for_clustering", "metric_value": MIN_ROUTE_TRIPS_FOR_CLUSTERING},
    ]
    return pd.concat([pd.DataFrame(summary_rows), cluster_summary], ignore_index=True)


def _svg_canvas(width: int, height: int, inner: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#f7f5ef" />'
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" fill="#1f2933">{escape(title)}</text>'
        f"{inner}</svg>"
    )


def _write_svg(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def save_vertical_bar_chart(df: pd.DataFrame, label_col: str, value_col: str, title: str, output_name: str, top_n: int = 15, percent: bool = False) -> None:
    chart_df = df.head(top_n).copy()
    width = 1200
    height = 650
    left_margin = 90
    right_margin = 40
    top_margin = 80
    bottom_margin = 210
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin
    bar_slot = chart_width / max(len(chart_df), 1)
    bar_width = bar_slot * 0.62
    max_value = max(float(chart_df[value_col].max()), 1e-9)

    parts = []
    for tick in range(0, 6):
        tick_value = max_value * tick / 5
        y = top_margin + chart_height - chart_height * tick / 5
        label = f"{tick_value:.1%}" if percent else f"{tick_value:,.0f}"
        parts.append(f'<line x1="{left_margin}" y1="{y}" x2="{width - right_margin}" y2="{y}" stroke="#d8dee4" stroke-width="1" />')
        parts.append(f'<text x="{left_margin - 10}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11" fill="#52606d">{escape(label)}</text>')

    for idx, row in enumerate(chart_df.itertuples(index=False), start=0):
        x = left_margin + idx * bar_slot + (bar_slot - bar_width) / 2
        value = float(getattr(row, value_col))
        bar_height = chart_height * (value / max_value)
        y = top_margin + chart_height - bar_height
        label = str(getattr(row, label_col))
        label = label if len(label) <= 28 else label[:25] + "..."
        parts.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" fill="#2f6690" rx="3" />')
        parts.append(f'<text x="{x + bar_width / 2}" y="{top_margin + chart_height + 24}" text-anchor="end" transform="rotate(35 {x + bar_width / 2} {top_margin + chart_height + 24})" font-family="Arial" font-size="11" fill="#1f2933">{escape(label)}</text>')
        value_text = f"{value:.1%}" if percent else f"{value:,.0f}"
        parts.append(f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Arial" font-size="11" fill="#1f2933">{escape(value_text)}</text>')

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), title))


def save_horizontal_cluster_chart(df: pd.DataFrame, label_col: str, value_col: str, title: str, output_name: str, percent: bool = False) -> None:
    chart_df = df.copy().sort_values(value_col, ascending=False)
    width = 1100
    height = max(500, 140 + len(chart_df) * 28)
    left_margin = 300
    right_margin = 90
    top_margin = 70
    chart_width = width - left_margin - right_margin
    max_value = max(float(chart_df[value_col].max()), 1e-9)

    parts = []
    for idx, row in enumerate(chart_df.itertuples(index=False), start=0):
        y = top_margin + idx * 28
        label = escape(str(getattr(row, label_col)))
        value = float(getattr(row, value_col))
        bar_width = chart_width * (value / max_value)
        value_text = f"{value:.1%}" if percent else f"{value:.2f}"
        parts.append(
            f'<text x="{left_margin - 10}" y="{y + 16}" text-anchor="end" font-family="Arial" font-size="12" fill="#1f2933">{label}</text>'
            f'<rect x="{left_margin}" y="{y}" width="{bar_width}" height="18" fill="#4a7c59" rx="3" />'
            f'<text x="{left_margin + bar_width + 8}" y="{y + 14}" font-family="Arial" font-size="11" fill="#1f2933">{escape(value_text)}</text>'
        )
    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), title))


def save_pca_cluster_plot(cluster_df: pd.DataFrame, output_name: str) -> None:
    width = 1100
    height = 760
    left_margin = 90
    right_margin = 50
    top_margin = 80
    bottom_margin = 90
    chart_width = width - left_margin - right_margin
    chart_height = height - top_margin - bottom_margin

    x_min = float(cluster_df["pca_component_1"].min())
    x_max = float(cluster_df["pca_component_1"].max())
    y_min = float(cluster_df["pca_component_2"].min())
    y_max = float(cluster_df["pca_component_2"].max())
    colors = ["#2f6690", "#d1495b", "#4a7c59", "#edae49", "#7b2cbf", "#bc6c25", "#00798c", "#6c757d"]

    def scale_x(value: float) -> float:
        return left_margin + chart_width * ((value - x_min) / max(x_max - x_min, 1e-9))

    def scale_y(value: float) -> float:
        return top_margin + chart_height - chart_height * ((value - y_min) / max(y_max - y_min, 1e-9))

    parts = []
    parts.append(f'<line x1="{left_margin}" y1="{top_margin + chart_height}" x2="{width - right_margin}" y2="{top_margin + chart_height}" stroke="#52606d" stroke-width="1" />')
    parts.append(f'<line x1="{left_margin}" y1="{top_margin}" x2="{left_margin}" y2="{top_margin + chart_height}" stroke="#52606d" stroke-width="1" />')

    legend_x = 110
    for cluster_id, frame in cluster_df.groupby("cluster_id", sort=True):
        color = colors[int(cluster_id) % len(colors)]
        for row in frame.itertuples(index=False):
            x = scale_x(float(row.pca_component_1))
            y = scale_y(float(row.pca_component_2))
            radius = 3 + min(float(row.trip_count) / 1500.0, 7.0)
            parts.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}" fill-opacity="0.6" />')
        parts.append(f'<rect x="{legend_x}" y="48" width="14" height="14" fill="{color}" rx="2" />')
        parts.append(f'<text x="{legend_x + 20}" y="60" font-family="Arial" font-size="12" fill="#1f2933">cluster {cluster_id}</text>')
        legend_x += 120

    _write_svg(REPORTS_FIGURES_DIR / output_name, _svg_canvas(width, height, "".join(parts), "PCA Projection of Route Clusters"))


def save_figures(route_df: pd.DataFrame, cluster_profiles: pd.DataFrame, cluster_df: pd.DataFrame) -> None:
    labeled_profiles = cluster_profiles.rename(columns={"suggested_cluster_label": "cluster_label"})
    save_vertical_bar_chart(route_df.sort_values("trip_count", ascending=False), "route_name", "trip_count", "Top 15 Routes by Trip Count", "top_routes_by_trip_count.svg")
    save_vertical_bar_chart(route_df.sort_values("total_revenue", ascending=False), "route_name", "total_revenue", "Top 15 Routes by Total Revenue", "top_routes_by_total_revenue.svg")
    save_horizontal_cluster_chart(labeled_profiles, "cluster_label", "avg_fare_per_mile", "Fare per Mile by Cluster", "fare_per_mile_by_cluster.svg")
    save_horizontal_cluster_chart(labeled_profiles, "cluster_label", "avg_duration_std", "Duration Variability by Cluster", "duration_variability_by_cluster.svg")
    save_horizontal_cluster_chart(labeled_profiles, "cluster_label", "airport_route_share", "Airport Route Share by Cluster", "airport_route_share_by_cluster.svg", percent=True)
    save_horizontal_cluster_chart(labeled_profiles, "cluster_label", "avg_trip_count", "Cluster Profile Comparison: Average Trip Count", "cluster_profile_comparison.svg")
    save_pca_cluster_plot(cluster_df, "pca_cluster_plot.svg")


def run_route_intelligence_workflow() -> dict[str, pd.DataFrame]:
    _ensure_output_dirs()
    trips_df = load_trip_data()
    cleaned_df, cleaning_stats = clean_route_trip_data(trips_df)
    enriched_df = add_route_flags(enrich_with_zone_metadata(cleaned_df))
    route_df = apply_route_sanity_filters(aggregate_routes(enriched_df))
    route_df_for_clustering, unknown_route_stats = exclude_unknown_routes_from_clustering(route_df)
    cluster_df, cluster_summary, _ = cluster_routes(route_df_for_clustering)
    cluster_profiles = build_cluster_profiles(cluster_df)
    cluster_label_map = cluster_profiles.set_index("cluster_id")["suggested_cluster_label"].to_dict()
    cluster_df = cluster_df.assign(cluster_label=cluster_df["cluster_id"].map(cluster_label_map))
    top_routes_by_cluster = build_top_routes_by_cluster(cluster_df, cluster_profiles)
    route_summary = build_route_intelligence_summary(cleaning_stats, route_df, route_df_for_clustering, unknown_route_stats, cluster_summary)

    outputs = {
        "route_intelligence_summary.csv": route_summary,
        "route_cluster_profiles.csv": cluster_profiles,
        "top_routes_by_cluster.csv": top_routes_by_cluster,
        "route_cluster_assignments.csv": cluster_df,
    }
    for output_name, output_df in outputs.items():
        output_df.to_csv(REPORTS_TABLES_DIR / output_name, index=False)

    save_figures(route_df_for_clustering, cluster_profiles, cluster_df)
    return outputs


def main() -> None:
    outputs = run_route_intelligence_workflow()
    print("Route intelligence clustering completed.")
    print(f"Summary saved to: {REPORTS_TABLES_DIR / 'route_intelligence_summary.csv'}")
    print("\nGenerated tables:")
    for output_name in outputs:
        print(f"- {output_name}")


if __name__ == "__main__":
    main()
