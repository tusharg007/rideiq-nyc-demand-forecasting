from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import HTTPException


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
BEST_MODEL_PATH = MODEL_ARTIFACTS_DIR / "best_demand_model.joblib"
BEST_MODEL_METADATA_PATH = MODEL_ARTIFACTS_DIR / "best_demand_model_metadata.json"


def _table_path(filename: str) -> Path:
    return REPORTS_TABLES_DIR / filename


def require_columns(df: pd.DataFrame, columns: list[str], source_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"{source_name} is missing required columns: {missing}",
        )


@lru_cache(maxsize=64)
def load_csv(filename: str) -> pd.DataFrame:
    file_path = _table_path(filename)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Required artifact not found: {filename}")
    return pd.read_csv(file_path)


@lru_cache(maxsize=1)
def load_model_metadata() -> dict:
    if not BEST_MODEL_METADATA_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Best model metadata artifact is not available. Run src/models/train_demand_models.py to persist it.",
        )
    return json.loads(BEST_MODEL_METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_best_model():
    if not BEST_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Best demand model artifact is not available. Run src/models/train_demand_models.py to persist it.",
        )
    return joblib.load(BEST_MODEL_PATH)
