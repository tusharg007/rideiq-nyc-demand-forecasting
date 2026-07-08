from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

try:
    import plotly.express as px

    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    px = None
    HAS_PLOTLY = False

PLOTLY_COLOR_SEQUENCE = ["#38BDF8", "#22C55E", "#F59E0B", "#EF4444", "#CBD5E1"]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def tables_dir() -> Path:
    return project_root() / "reports" / "tables"


def figures_dir() -> Path:
    return project_root() / "reports" / "figures"


def assets_dir() -> Path:
    return project_root() / "dashboard" / "assets"


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(tables_dir() / filename)


def load_css() -> None:
    css_path = assets_dir() / "style.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def render_page_header(page_title: str, page_description: str) -> None:
    st.markdown(
        f"""
        <div class="ri-page-header">
            <div class="ri-page-brand">RideIQ 2.0</div>
            <div class="ri-page-subbrand">NYC Taxi Demand Forecasting, Fleet Allocation &amp; Route Intelligence</div>
            <h1 class="ri-page-title">{page_title}</h1>
            <p class="ri-page-description">{page_description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def to_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    output = df.copy()
    for column in columns:
        if column in output.columns:
            output[column] = pd.to_numeric(output[column], errors="coerce")
    return output


def find_first_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    lowercase_map = {column.lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lowercase_map:
            return lowercase_map[candidate.lower()]
    return None


def safe_metric_lookup(
    df: pd.DataFrame,
    key: str,
    key_column_candidates: Iterable[str],
    value_column_candidates: Iterable[str],
    warn: bool = False,
) -> str | float | int | None:
    key_column = find_first_column(df, key_column_candidates)
    value_column = find_first_column(df, value_column_candidates)
    if key_column is None or value_column is None:
        if warn:
            st.warning(
                f"Could not find metric columns for '{key}'. Available columns: {list(df.columns)}"
            )
        return None

    matches = df.loc[df[key_column].astype(str) == str(key), value_column]
    if matches.empty:
        if warn:
            st.warning(f"Metric '{key}' was not found in column '{key_column}'.")
        return None
    return matches.iloc[0]


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    help_block = (
        f'<div class="ri-metric-help">{help_text}</div>' if help_text else ""
    )
    st.markdown(
        f"""
        <div class="ri-metric-card">
            <div class="ri-metric-label">{label}</div>
            <div class="ri-metric-value">{value}</div>
            {help_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_pct(value: float | int | str | None, decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.{decimals}f}%"


def format_int(value: float | int | str | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{int(round(float(value))):,}"


def format_number(value: float | int | str | None, decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    numeric_value = float(value)
    if numeric_value.is_integer():
        return f"{int(numeric_value):,}"
    return f"{numeric_value:,.{decimals}f}"


def render_svg(relative_path: str, caption: str | None = None) -> None:
    full_path = figures_dir() / relative_path
    if full_path.exists():
        st.image(str(full_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: {relative_path}")


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str | None = None,
    horizontal: bool = False,
    barmode: str = "relative",
) -> None:
    if x not in df.columns or y not in df.columns:
        st.warning(
            f"Chart '{title}' could not render because required columns are missing. "
            f"Needed: {x}, {y}. Available: {list(df.columns)}"
        )
        return

    chart_df = df.copy()
    if HAS_PLOTLY:
        fig = px.bar(
            chart_df,
            x=y if horizontal else x,
            y=x if horizontal else y,
            color=color if color and color in chart_df.columns else None,
            title=title,
            template="plotly_dark",
            color_discrete_sequence=PLOTLY_COLOR_SEQUENCE,
        )
        fig.update_layout(
            height=420,
            margin=dict(l=20, r=20, t=60, b=20),
            barmode=barmode,
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#F8FAFC"),
            title_font=dict(color="#F8FAFC", size=18),
            xaxis=dict(
                title_font=dict(color="#CBD5E1"),
                tickfont=dict(color="#CBD5E1"),
                gridcolor="#334155",
                zerolinecolor="#334155",
            ),
            yaxis=dict(
                title_font=dict(color="#CBD5E1"),
                tickfont=dict(color="#CBD5E1"),
                gridcolor="#334155",
                zerolinecolor="#334155",
            ),
            legend=dict(font=dict(color="#F8FAFC")),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.subheader(title)
        if horizontal:
            st.dataframe(chart_df[[x, y]], use_container_width=True, hide_index=True)
        else:
            st.bar_chart(chart_df.set_index(x)[[y]])


def data_table(df: pd.DataFrame, height: int = 320) -> None:
    st.dataframe(df, use_container_width=True, hide_index=True, height=height)


def debug_columns(label: str, df: pd.DataFrame) -> None:
    if not st.session_state.get("show_debug_details", False):
        return
    with st.expander(f"Debug: {label} columns", expanded=False):
        st.write(list(df.columns))
