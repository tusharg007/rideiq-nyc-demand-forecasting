from __future__ import annotations

from api.services.artifact_loader import load_csv


def get_route_clusters() -> list[dict]:
    return load_csv("route_cluster_profiles.csv").to_dict(orient="records")


def get_top_routes(cluster_label: str | None = None, limit: int = 20) -> list[dict]:
    df = load_csv("top_routes_by_cluster.csv")
    if cluster_label is not None and "cluster_label" in df.columns:
        df = df[df["cluster_label"] == cluster_label]
    return df.head(limit).to_dict(orient="records")
