from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

REQUIRED_FILES = [
    "raw_data_audit_summary.csv",
    "demand_feature_summary.csv",
    "demand_by_borough.csv",
    "demand_by_hour.csv",
    "demand_by_zone.csv",
    "demand_by_day_of_week.csv",
    "forecasting_baseline_metrics.csv",
    "ml_model_metrics.csv",
    "ml_vs_baseline_comparison.csv",
    "ml_vs_baseline_by_demand_bucket.csv",
    "ml_best_model_error_by_borough.csv",
    "ml_best_model_error_by_hour.csv",
    "ml_feature_importance.csv",
    "fleet_allocation_metrics.csv",
    "fleet_allocation_by_hour.csv",
    "fleet_allocation_by_borough.csv",
    "route_cluster_profiles.csv",
    "top_routes_by_cluster.csv",
    "route_intelligence_summary.csv",
]


def main() -> None:
    print("Validating dashboard data files...\n")
    missing = []
    for filename in REQUIRED_FILES:
        file_path = TABLES_DIR / filename
        if not file_path.exists():
            missing.append(filename)
            print(f"[MISSING] {filename}")
            continue

        try:
            df = pd.read_csv(file_path, nrows=5)
            print(f"[OK] {filename}")
            print(f"     columns: {list(df.columns)}")
        except Exception as exc:  # pragma: no cover
            print(f"[ERROR] {filename}: {exc}")

    if missing:
        print("\nMissing files detected:")
        for filename in missing:
            print(f"- {filename}")
    else:
        print("\nAll required dashboard CSV files are present.")


if __name__ == "__main__":
    main()
