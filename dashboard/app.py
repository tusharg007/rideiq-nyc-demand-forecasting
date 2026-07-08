from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils import load_css  # noqa: E402
from views import (  # noqa: E402
    demand_analytics,
    executive_summary,
    fleet_allocation,
    forecasting_performance,
    limitations_future_work,
    model_diagnostics,
    route_intelligence,
)


st.set_page_config(
    page_title="RideIQ 2.0 Dashboard",
    page_icon=":taxi:",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

PAGES = {
    "Executive Summary": executive_summary.render,
    "Demand Analytics": demand_analytics.render,
    "Forecasting Performance": forecasting_performance.render,
    "Model Diagnostics": model_diagnostics.render,
    "Fleet Allocation": fleet_allocation.render,
    "Route Intelligence": route_intelligence.render,
    "Limitations & Future Work": limitations_future_work.render,
}


def main() -> None:
    with st.sidebar:
        st.header("Navigation")
        selected_page = st.radio(
            "Choose a section",
            list(PAGES.keys()),
            label_visibility="collapsed",
        )
        st.checkbox(
            "Show debug details",
            key="show_debug_details",
            value=False,
            help="Reveal data-column debug expanders for troubleshooting.",
        )
        st.divider()
        st.markdown(
            "\n".join(
                [
                    "**Dashboard principles**",
                    "- Loads saved CSV outputs only",
                    "- No retraining or heavy recompute",
                    "- Business-focused interpretation",
                    "- Stable before stylish",
                ]
            )
        )

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
