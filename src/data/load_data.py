"""Shared data-loading helpers for RideIQ 2.0.

The project keeps raw source files immutable under data/raw. Downstream scripts
should read from these helpers so paths and required inputs stay consistent.
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

YELLOW_TAXI_FILES = {
    "2024-01": RAW_DATA_DIR / "yellow_tripdata_2024-01.parquet",
    "2024-02": RAW_DATA_DIR / "yellow_tripdata_2024-02.parquet",
    "2024-03": RAW_DATA_DIR / "yellow_tripdata_2024-03.parquet",
}

TAXI_ZONE_LOOKUP_FILE = RAW_DATA_DIR / "taxi_zone_lookup.csv"
TAXI_ZONES_SHAPEFILE = RAW_DATA_DIR / "taxi_zones" / "taxi_zones.shp"


def require_file(path: Path) -> Path:
    """Return a path if it exists, otherwise raise a clear error."""
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return path


def validate_raw_data_files() -> None:
    """Confirm all required raw files are available before an audit run."""
    for path in YELLOW_TAXI_FILES.values():
        require_file(path)
    require_file(TAXI_ZONE_LOOKUP_FILE)


def load_yellow_taxi_month(month: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Load one monthly yellow taxi parquet file.

    Parameters
    ----------
    month:
        Month key in YYYY-MM format. Supported values are 2024-01, 2024-02,
        and 2024-03 for the Step 1 raw data audit.
    columns:
        Optional subset of columns to read from parquet.
    """
    if month not in YELLOW_TAXI_FILES:
        valid_months = ", ".join(YELLOW_TAXI_FILES)
        raise ValueError(f"Unsupported month '{month}'. Expected one of: {valid_months}")

    return pd.read_parquet(require_file(YELLOW_TAXI_FILES[month]), columns=columns)


def load_taxi_zone_lookup() -> pd.DataFrame:
    """Load the NYC TLC taxi zone lookup table."""
    return pd.read_csv(require_file(TAXI_ZONE_LOOKUP_FILE))
