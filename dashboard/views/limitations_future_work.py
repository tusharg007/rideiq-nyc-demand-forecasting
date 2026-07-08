from __future__ import annotations

import streamlit as st

from utils import render_page_header


def render() -> None:
    render_page_header(
        "Limitations & Future Work",
        "A clear statement of what the TLC data supports, what it does not, and where the project could go next."
    )
    st.markdown(
        "\n".join(
            [
                "- TLC data lacks actual driver supply, rider wait time, cancellations, driver IDs, commissions, and surge pricing.",
                "- Fleet allocation uses simulated supply at 85% of observed demand.",
                "- Route clustering is descriptive and should not be interpreted as causal or as pricing optimization.",
                "- Future work includes weather data, events, real-time inference, FastAPI, and a map-based UI.",
            ]
        )
    )
