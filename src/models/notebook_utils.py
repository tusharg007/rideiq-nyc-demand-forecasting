"""Notebook helpers for loading saved RideIQ report artifacts."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


def resolve_project_root(start_path: Path | None = None) -> Path:
    """Return the project root whether the notebook starts in project or notebook dir."""
    project_root = (start_path or Path.cwd()).resolve()
    if project_root.name == "notebooks":
        project_root = project_root.parent
    return project_root


def ensure_src_on_path(project_root: Path) -> Path:
    """Append the src directory to sys.path for notebook imports."""
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.append(str(src_path))
    return src_path


def load_report_tables(tables_dir: Path, file_names: list[str]) -> dict[str, pd.DataFrame]:
    """Load a set of CSV report tables and fail early if any are missing."""
    missing_files = [file_name for file_name in file_names if not (tables_dir / file_name).exists()]
    if missing_files:
        missing_text = ", ".join(sorted(missing_files))
        raise FileNotFoundError(
            f"Missing saved report tables in {tables_dir}. Run the corresponding phase script first: {missing_text}"
        )

    return {
        file_name: pd.read_csv(tables_dir / file_name)
        for file_name in file_names
    }
