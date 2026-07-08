from __future__ import annotations

import streamlit as st

from utils import (
    bar_chart,
    data_table,
    debug_columns,
    load_csv,
    render_page_header,
    to_numeric,
)


def render() -> None:
    render_page_header(
        "Model Diagnostics",
        "Where ML improves over the strongest baseline, where it still fails, and which features matter most."
    )
    st.write(
        "This section is intentionally candid. Better average accuracy does not mean the model behaves equally well in every operating context."
    )

    bucket_df = to_numeric(load_csv("ml_vs_baseline_by_demand_bucket.csv"), ["best_ml_wape", "baseline_wape"])
    borough_df = to_numeric(load_csv("ml_best_model_error_by_borough.csv"), ["wape", "mae", "rmse", "smape"])
    hour_df = to_numeric(load_csv("ml_best_model_error_by_hour.csv"), ["hour", "wape", "mae", "rmse", "smape"])
    importance_df = to_numeric(load_csv("ml_feature_importance.csv"), ["importance"])

    split = st.selectbox("Diagnostics split", ["test", "validation"], index=0)
    bucket_split = bucket_df.loc[bucket_df.get("split") == split]
    borough_split = borough_df.loc[borough_df.get("split") == split]
    hour_split = hour_df.loc[hour_df.get("split") == split]

    bucket_plot = bucket_split[["demand_bucket", "best_ml_wape", "baseline_wape"]].melt(
        id_vars="demand_bucket",
        var_name="series",
        value_name="wape",
    ) if all(col in bucket_split.columns for col in ["demand_bucket", "best_ml_wape", "baseline_wape"]) else bucket_split

    bar_chart(
        bucket_plot,
        "demand_bucket",
        "wape",
        f"ML vs baseline by demand bucket ({split})",
        color="series",
        barmode="group",
    )
    bar_chart(borough_split.sort_values("wape"), "pickup_borough", "wape", f"Best-model WAPE by borough ({split})")
    bar_chart(hour_split.sort_values("hour"), "hour", "wape", f"Best-model WAPE by hour ({split})")

    top_features = importance_df.head(12).sort_values("importance") if "importance" in importance_df.columns else importance_df
    feature_col = "feature_name" if "feature_name" in top_features.columns else top_features.columns[0]
    bar_chart(top_features, feature_col, "importance", "Top feature importances", horizontal=True)

    st.markdown(
        "\n".join(
            [
                "- ML improves over the strongest baseline across high, medium, and low demand buckets.",
                "- Zero-demand zone-hours remain difficult because the model sometimes predicts small positive demand when actual demand is zero.",
                "- WAPE is not meaningful for zero-demand-only groups because actual total demand is zero.",
                "- sMAPE stays high partly because zero-demand rows are common.",
                "- Feature importance is directional, not causal.",
            ]
        )
    )

    st.subheader("Demand-bucket diagnostic table")
    data_table(bucket_split)
    debug_columns("ml_vs_baseline_by_demand_bucket.csv", bucket_df)
    debug_columns("ml_best_model_error_by_borough.csv", borough_df)
    debug_columns("ml_best_model_error_by_hour.csv", hour_df)
    debug_columns("ml_feature_importance.csv", importance_df)
