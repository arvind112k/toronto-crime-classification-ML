"""Interactive Streamlit dashboard for Toronto Crime Classification & Spatial Exploration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

from src.toronto_crime.config import (
    DEFAULT_MODEL_PATH,
    DOW_TO_NUM,
    MCI_CATEGORIES,
    MONTH_TO_NUM,
    TORONTO_CENTER_LAT,
    TORONTO_CENTER_LON,
)
from src.toronto_crime.data import clean_data
from src.toronto_crime.predict import load_model_bundle, predict_incidents

st.set_page_config(
    page_title="Toronto Crime Classification & Spatial Explorer",
    layout="wide",
)

CATEGORY_COLORS = {
    "Assault": [231, 76, 60, 180],
    "Auto Theft": [52, 152, 219, 180],
    "Break and Enter": [243, 156, 18, 180],
    "Robbery": [155, 89, 182, 180],
    "Theft Over": [46, 204, 113, 180],
}


@st.cache_data
def load_exploration_data(csv_path: str | None) -> pd.DataFrame:
    """Load local MCI CSV if available, otherwise generate a realistic Toronto sample."""
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path, nrows=15000)
        return clean_data(df)

    rng = np.random.default_rng(42)
    n = 600
    neighbourhoods = [
        "Waterfront Communities-The Island (77)",
        "Church-Yonge Corridor (75)",
        "Moss Park (73)",
        "Kensington-Chinatown (78)",
        "Annex (95)",
        "Victoria Village (43)",
        "Corso Italia-Davenport (92)",
    ]
    divisions = ["D51", "D52", "D14", "D53", "D32"]
    loc_types = [
        "Apartment (Rooming House, Condo)",
        "Streets, Roads, Highways (Bicycle Path, Private Road)",
        "Parking Lots (Apt., Commercial Or Non-Commercial)",
        "Commercial Dwelling Unit (Hotel, Motel, B & B, Short Term Rental)",
    ]
    premises = ["Apartment", "Outside", "Commercial", "House"]

    return pd.DataFrame(
        {
            "REPORT_YEAR": rng.integers(2019, 2025, size=n),
            "REPORT_MONTH": rng.choice(list(MONTH_TO_NUM.keys()), size=n),
            "REPORT_DAY": rng.integers(1, 29, size=n),
            "REPORT_HOUR": rng.integers(0, 24, size=n),
            "REPORT_DOW": rng.choice(list(DOW_TO_NUM.keys()), size=n),
            "DIVISION": rng.choice(divisions, size=n),
            "NEIGHBOURHOOD_140": rng.choice(neighbourhoods, size=n),
            "LOCATION_TYPE": rng.choice(loc_types, size=n),
            "PREMISES_TYPE": rng.choice(premises, size=n),
            "LONG_WGS84": TORONTO_CENTER_LON + rng.normal(0.0, 0.045, size=n),
            "LAT_WGS84": TORONTO_CENTER_LAT + rng.normal(0.0, 0.030, size=n),
            "MCI_CATEGORY": rng.choice(
                MCI_CATEGORIES,
                size=n,
                p=[0.52, 0.16, 0.19, 0.09, 0.04],
            ),
        }
    )


def main() -> None:
    st.title("Toronto Major Crime Classification & Geospatial Explorer")
    st.caption(
        "Explore Toronto Major Crime Indicators (MCI) patterns on an interactive map "
        "and run calibrated predictions with per-prediction SHAP explanations."
    )

    with st.sidebar:
        st.header("Data & Model Settings")
        csv_input = st.text_input("Optional MCI CSV path", value="data/major-crime-indicators.csv")
        model_path_input = st.text_input("Model bundle path", value=str(DEFAULT_MODEL_PATH))

    df = load_exploration_data(csv_input)
    df["color"] = df["MCI_CATEGORY"].map(lambda c: CATEGORY_COLORS.get(c, [180, 180, 180, 160]))

    tab_explore, tab_predict = st.tabs(["Geospatial Explorer", "Live Prediction & SHAP"])

    with tab_explore:
        selected_cats = st.multiselect(
            "Filter MCI_CATEGORY",
            options=sorted(df["MCI_CATEGORY"].unique().tolist()),
            default=sorted(df["MCI_CATEGORY"].unique().tolist()),
        )
        filtered = df[df["MCI_CATEGORY"].isin(selected_cats)]

        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Toronto Incident Hotspot Map")
            deck = pdk.Deck(
                initial_view_state=pdk.ViewState(
                    latitude=TORONTO_CENTER_LAT,
                    longitude=TORONTO_CENTER_LON,
                    zoom=11,
                    pitch=35,
                ),
                layers=[
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=filtered,
                        get_position="[LONG_WGS84, LAT_WGS84]",
                        get_fill_color="color",
                        get_radius=95,
                        pickable=True,
                    )
                ],
                tooltip={"text": "{MCI_CATEGORY}\n{NEIGHBOURHOOD_140}\nHour: {REPORT_HOUR}"},
            )
            st.pydeck_chart(deck)

        with col2:
            st.subheader("Category Breakdown")
            counts = filtered["MCI_CATEGORY"].value_counts().reset_index()
            counts.columns = ["MCI_CATEGORY", "Count"]
            fig_bar = px.bar(
                counts,
                x="Count",
                y="MCI_CATEGORY",
                orientation="h",
                color="MCI_CATEGORY",
            )
            fig_bar.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Hourly Crime Pattern")
        hourly = filtered.groupby(["REPORT_HOUR", "MCI_CATEGORY"]).size().reset_index(name="Count")
        fig_line = px.line(hourly, x="REPORT_HOUR", y="Count", color="MCI_CATEGORY")
        st.plotly_chart(fig_line, use_container_width=True)

    with tab_predict:
        st.subheader("Predict MCI_CATEGORY for an Incident")
        model_path = Path(model_path_input)
        if not model_path.exists():
            st.warning(
                f"No trained model found at `{model_path}`. "
                "Train one via `python -m src.toronto_crime.train --data-path <csv>`."
            )
            return

        bundle = load_model_bundle(model_path)
        st.info(
            f"Loaded model: **{bundle.get('model_name')}** | Version: **{bundle.get('model_version')}**"
        )

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                report_year = st.number_input(
                    "REPORT_YEAR", min_value=2014, max_value=2035, value=2024
                )
                report_month = st.selectbox("REPORT_MONTH", list(MONTH_TO_NUM.keys()), index=0)
                report_day = st.number_input("REPORT_DAY", min_value=1, max_value=31, value=15)
                report_hour = st.slider("REPORT_HOUR", min_value=0, max_value=23, value=22)
            with c2:
                report_dow = st.selectbox("REPORT_DOW", list(DOW_TO_NUM.keys()), index=4)
                division = st.text_input("DIVISION", value="D51")
                neighbourhood = st.text_input(
                    "NEIGHBOURHOOD_140",
                    value="Waterfront Communities-The Island (77)",
                )
            with c3:
                location_type = st.text_input(
                    "LOCATION_TYPE",
                    value="Apartment (Rooming House, Condo)",
                )
                premises_type = st.text_input("PREMISES_TYPE", value="Apartment")
                lat = st.number_input("LAT_WGS84", value=43.6491, format="%.4f")
                lon = st.number_input("LONG_WGS84", value=-79.3908, format="%.4f")

            include_shap = st.checkbox("Compute per-prediction SHAP explanation", value=True)
            submitted = st.form_submit_button("Predict Crime Category")

        if submitted:
            payload = {
                "REPORT_YEAR": int(report_year),
                "REPORT_MONTH": report_month,
                "REPORT_DAY": int(report_day),
                "REPORT_HOUR": int(report_hour),
                "REPORT_DOW": report_dow,
                "DIVISION": division,
                "NEIGHBOURHOOD_140": neighbourhood,
                "LOCATION_TYPE": location_type,
                "PREMISES_TYPE": premises_type,
                "LONG_WGS84": float(lon),
                "LAT_WGS84": float(lat),
            }
            result = predict_incidents(payload, bundle=bundle, include_shap=include_shap)[0]
            st.success(f"Predicted MCI_CATEGORY: **{result.predicted_mci_category}**")

            prob_df = pd.DataFrame(
                [
                    {"Category": k, "Probability": v}
                    for k, v in sorted(
                        result.probabilities.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                ]
            )
            st.plotly_chart(
                px.bar(prob_df, x="Probability", y="Category", orientation="h"),
                use_container_width=True,
            )

            if result.top_shap_features:
                shap_df = pd.DataFrame([s.model_dump() for s in result.top_shap_features])
                st.subheader("Top SHAP Feature Contributions")
                st.plotly_chart(
                    px.bar(
                        shap_df,
                        x="shap_value",
                        y="feature",
                        orientation="h",
                        color="shap_value",
                    ),
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
