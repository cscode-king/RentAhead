import base64
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from prediction_service import (
    build_input_dataframe,
    load_model,
    make_prediction,
    normalise_location_code,
)
from supabase_utils import (
    delete_saved_prediction,
    fetch_saved_predictions,
    get_current_user,
    is_supabase_configured,
    restore_user_session,
    save_prediction_to_supabase,
    sign_in_user,
    sign_out_user,
    sign_up_user,
)
APP_TITLE = "RentAhead"
APP_SUBTITLE = "Estimate and compare London rental prices using machine learning"
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "rentahead-logo.png"
MODEL_FILE_NAME = "data/cleaned_data.csv"
ACCESS_TOKEN_QUERY_KEY = "sb_access_token"
REFRESH_TOKEN_QUERY_KEY = "sb_refresh_token"

PAGES = [
    "Home",
    "Predict Rent",
    "Compare Scenarios",
    "Insights",
    "Saved Predictions",
]

PAGE_LABELS = {
    "Home": "Home",
    "Predict Rent": "Predict Rent",
    "Compare Scenarios": "Compare",
    "Insights": "Insights",
    "Saved Predictions": "Saved",
}

PROPERTY_TYPE_OPTIONS = [
    "Flat",
    "Apartment",
    "Studio",
    "Terraced",
    "Semi-Detached",
    "Detached",
    "House",
    "Ground Flat",
    "Penthouse",
]

FURNISH_TYPE_OPTIONS = [
    "Furnished",
    "Unfurnished",
    "Part Furnished",
    "Unknown",
]

LET_TYPE_OPTIONS = [
    "Long term",
    "Short term",
    "Unknown",
]

DEFAULT_FORM_VALUES = {
    "bedrooms": 0,
    "bathrooms": 0,
    "avg_distance_to_nearest_station": 0.0,
    "nearest_station_count": 0,
    "property_type": "Flat",
    "furnish_type": "Unfurnished",
    "let_type": "Long term",
    "location_code": "",
}

SAMPLE_PROPERTY_A_VALUES = {
    "bedrooms": 2,
    "bathrooms": 1,
    "avg_distance_to_nearest_station": 0.7,
    "nearest_station_count": 3,
    "property_type": "Flat",
    "furnish_type": "Furnished",
    "let_type": "Long term",
    "location_code": "SW11",
}

SAMPLE_PROPERTY_B_VALUES = {
    "bedrooms": 2,
    "bathrooms": 2,
    "avg_distance_to_nearest_station": 0.4,
    "nearest_station_count": 4,
    "property_type": "Apartment",
    "furnish_type": "Furnished",
    "let_type": "Long term",
    "location_code": "E14",
}

SCENARIO_A_DEFAULTS = {
    "bedrooms": 1,
    "bathrooms": 1,
    "avg_distance_to_nearest_station": 0.8,
    "nearest_station_count": 2,
    "property_type": "Flat",
    "furnish_type": "Furnished",
    "let_type": "Long term",
    "location_code": "SE1",
}

SCENARIO_B_DEFAULTS = {
    "bedrooms": 2,
    "bathrooms": 2,
    "avg_distance_to_nearest_station": 0.4,
    "nearest_station_count": 4,
    "property_type": "Apartment",
    "furnish_type": "Furnished",
    "let_type": "Long term",
    "location_code": "E14",
}

FEATURE_EXPLANATIONS = [
    ("Bedrooms", "More bedrooms generally increase rent by allowing more occupants."),
    ("Bathrooms", "Additional bathrooms can make a property more desirable, increase predicted rent."),
    ("Property Type", "Different property types (e.g. flat, house, studio) have different typical rent levels."),
    ("Furnish Type", "Furnished and unfurnished properties can have different rent ranges."),
    ("Let Type", "Short-term and long-term lets may be priced differently, changing the rent prediction."),
    ("Location Code", "Location is a key factor, with some areas having higher rents than others."),
    ("Distance to Nearest Station", "Properties closer to stations are often more desirable, therefore increasing predicted rent."),
    ("Nearby Station Count", "More nearby stations can improve connectivity and appeal, increasing rent."),
]

INSIGHT_USAGE_TIPS = [
    "Enter realistic property details to produce more accurate estimates.",
    "Use the Compare feature to see how different setups affect rent.",
    "Treat the estimate as a guide, not an exact price for all properties with that configuration.",
    "Small changes in inputs can lead to different results.",
]

ESTIMATE_LIMITATIONS = [
    "Estimates are generated using a machine learning model with the input features.",
    "They are based on historical trends in rent across London",
    "Actual rent may vary based on multiple external factors and market demand.",
    "This is not an official valuation or guaranteed rent.",
]


HOME_STEPS = [
    ("1", "Enter property configuration", "Add bedroom and bathroom counts, property type, furnishing, postcode and let type."),
    ("2", "Model evaluates property features", "The prediction pipeline validates inputs, applies preprocessing and gives a prediction."),
    ("3", "View estimated monthly rent", "See the predicted monthly rent and choose to save it to review later."),
]

WHY_USE_POINTS = [
    ("Provides a rental estimation", "Generates rent estimates using a trained machine learning model."),
    ("London-specific data", "Built using historical rental data from properties throughout London."),
    ("Compare different properties", "Test different property configurations to see how rent estimates change."),
]


st.set_page_config(
    page_title="RentAhead",
    page_icon= "assets/rentahead-logo.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def apply_custom_styling():
    st.markdown(
        """
        <style>
            html, body, [class*="css"] {
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            }

            .stApp {
                background: transparent;
                color: #0f172a;
            }

            .stApp::before {
                content: "";
                position: fixed;
                inset: 0;
                background: linear-gradient(rgba(248, 250, 252, 0.92), rgba(241, 245, 249, 0.95));
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                z-index: -2;
            }

            .stApp::after {
                content: "";
                position: fixed;
                inset: 0;
                background:
                    radial-gradient(circle at top left, rgba(14, 165, 233, 0.12), transparent 22%),
                    radial-gradient(circle at top right, rgba(15, 118, 110, 0.10), transparent 24%);
                z-index: -1;
            }

            .block-container {
                max-width: 1220px;
                padding-top: 3.2rem;
                padding-bottom: 2rem;
            }

            [data-testid="stSidebar"] {
                display: none;
            }

            [data-testid="collapsedControl"] {
                display: none;
            }

            [data-testid="stHeader"] {
                background: transparent;
            }


            [data-testid="stToolbar"],
            [data-testid="stDecoration"],
            #MainMenu {
                display: none !important;
            }

            .st-key-top_nav_bar {
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                z-index: 999999 !important;
                pointer-events: auto !important;
            }

            .st-key-top_nav_bar * {
                pointer-events: auto !important;
            }

            .top-nav,
            .st-key-top_nav_bar {
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                z-index: 1000;
                padding: 0.85rem 2rem;
                background: rgba(255, 255, 255, 0.92);
                border-bottom: 1px solid rgba(148, 163, 184, 0.16);
                box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
            }

            .st-key-top_nav_bar {
                pointer-events: auto;
            }

            .st-key-top_nav_bar [data-testid="stHorizontalBlock"] {
                align-items: center;
            }

            .top-nav-brand {
                display: flex;
                align-items: center;
                gap: 0.8rem;
            }

            .top-nav-icon {
                margin-top: -6px;
                width: 50px;
                height: 50px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                border-radius: 14px;
                overflow: hidden;
                padding: 2px
                flex-shrink: 0;
                border: 1px solid rgba(0,0,0,0.1);
                background-color: #f5f5f5;
            }

            .top-nav-icon img {
                width: 100%;
                height: 100%;
                object-fit: contain;
                display: block;
            }

            .top-nav-title {
                color: #0f172a;
                font-size: 1.15rem;
                font-weight: 800;
                line-height: 1.1;
                margin: 0;
            }

            .top-nav-subtitle {
                color: #64748b;
                font-size: 0.84rem;
                font-weight: 600;
                margin-top: 0.15rem;
            }

            .st-key-top_nav_bar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {
                gap: 3rem;
                justify-content: center !important;
            }

            .st-key-top_nav_bar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] > div {
                flex: 0 0 auto !important;
                width: auto !important;
                min-width: unset !important;
            }

            .st-key-top_nav_bar .stButton button {
                min-height: 38px;
                padding: 0.42rem 0.78rem;
                border-radius: 999px;
                font-size: 0.88rem;
                font-weight: 700;
                box-shadow: none;
                transition: all 0.18s ease;
                white-space: nowrap;
            }

            .st-key-top_nav_bar .stButton button[kind="secondary"] {
                background: transparent;
                color: #475569;
                border: 1px solid transparent;
            }

            .st-key-top_nav_bar .stButton button[kind="secondary"]:hover {
                background: rgba(15, 118, 110, 0.08);
                color: #0f766e;
                border-color: rgba(15, 118, 110, 0.12);
            }

            .st-key-top_nav_bar .stButton button[kind="primary"] {
                background: #0f766e;
                color: #ffffff;
                border-color: rgba(15, 118, 110, 0.22);
                box-shadow: 0 10px 22px rgba(15, 118, 110, 0.16);
            }

            .hero-shell,
            .surface-card {
                background: rgba(255, 255, 255, 0.84);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 28px;
                box-shadow: 0 24px 60px rgba(15, 23, 42, 0.06);
            }

            .hero-shell {
                position: relative;
                padding: 2.1rem 2.2rem;
                margin-bottom: 1rem;
                border-radius: 28px;

                background: linear-gradient(
                    135deg,
                    rgba(255, 255, 255, 0.95),
                    rgba(248, 250, 252, 0.92)
                );

                border: 1px solid rgba(148, 163, 184, 0.14);

                box-shadow: 0 10px 22px rgba(15, 23, 42, 0.045);
            }

            .hero-shell::before {
                content: "";
                position: absolute;
                inset: 0;
                border-radius: 28px;

                background:
                    radial-gradient(circle at top left, rgba(14, 165, 233, 0.06), transparent 40%),
                    radial-gradient(circle at bottom right, rgba(15, 118, 110, 0.05), transparent 45%);

                pointer-events: none;
            }



            .surface-card {
                padding: 1.4rem 1.45rem 1.25rem 1.45rem;
                margin-bottom: 1rem;
            }

            .surface-card:empty {
                display: none;
            }

            .hero-title {
                font-size: 3rem;
                line-height: 1.04;
                font-weight: 800;
                color: #0f172a;
                margin: 0 0 0.55rem 0;
            }

            .hero-subtitle {
                font-size: 1.02rem;
                line-height: 1.7;
                color: #475569;
                max-width: 760px;
                margin-bottom: 1.25rem;
            }

            .mini-grid,
            .feature-grid,
            .insight-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.9rem;
            }

            .mini-stat,
            .feature-card,
            .insight-card {
                background: rgba(255, 255, 255, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 20px;
                padding: 1rem;
            }

            .insight-square-card {
                min-height: 310px;
                background: rgba(255, 255, 255, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 22px;
                padding: 1.35rem 1.45rem;
                box-shadow: 0 18px 46px rgba(15, 23, 42, 0.05);
            }

            .insight-list {
                margin: 0.9rem 0 0 0;
                padding-left: 1.15rem;
                color: #0f172a;
                font-size: 0.95rem;
                line-height: 1.75;
            }

            .insight-list li {
                margin-bottom: 0.75rem;
            }

            .flow-card {
                display: grid;
                grid-template-columns: 1fr auto 1fr auto 1fr;
                gap: 1rem;
                align-items: stretch;
                background: rgba(255, 255, 255, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 24px;
                padding: 1.15rem;
                box-shadow: 0 18px 46px rgba(15, 23, 42, 0.05);
                margin-bottom: 1rem;
            }

            .flow-step {
                padding: 0.8rem 0.85rem;
            }

            .flow-arrow {
                display: flex;
                align-items: center;
                justify-content: center;
                color: #0f172a;
                font-size: 1.8rem;
                font-weight: 800;
                padding: 0 0.2rem;
            }

            .mini-stat-label,
            .feature-label,
            .insight-label {
                font-size: 0.74rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #64748b;
                font-weight: 700;
                margin-bottom: 0.35rem;
            }

            .mini-stat-value,
            .feature-title,
            .insight-title {
                color: #0f172a;
                font-size: 1rem;
                font-weight: 700;
                line-height: 1.4;
                margin-bottom: 0.3rem;
            }

            .feature-text,
            .insight-text,
            .body-text {
                color: #64748b;
                font-size: 0.95rem;
                line-height: 1.65;
                margin: 0;
            }

            .section-label {
                color: #0f766e;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-size: 0.78rem;
                font-weight: 800;
                margin-bottom: 0.55rem;
            }

            .section-title {
                font-size: 1.2rem;
                font-weight: 800;
                color: #0f172a;
                margin-bottom: 0.35rem;
            }

            .section-subtitle {
                color: #64748b;
                font-size: 0.95rem;
                line-height: 1.6;
                margin-bottom: 1rem;
            }

            .result-card {
                background: linear-gradient(160deg, #0f172a 0%, #162033 58%, #17324b 100%);
                border-radius: 28px;
                padding: 1.6rem;
                color: #f8fafc;
                box-shadow: 0 30px 70px rgba(15, 23, 42, 0.20);
                margin-bottom: 0.9rem;
                border: 1px solid rgba(255, 255, 255, 0.08);
            }

            .result-kicker {
                color: rgba(226, 232, 240, 0.84);
                text-transform: uppercase;
                font-size: 0.78rem;
                letter-spacing: 0.12em;
                font-weight: 700;
                margin-bottom: 0.45rem;
            }

            .result-price {
                font-size: 3rem;
                line-height: 1;
                font-weight: 800;
                margin-bottom: 0.75rem;
                color: #ffffff;
            }

            .result-description {
                color: rgba(226, 232, 240, 0.88);
                font-size: 0.98rem;
                line-height: 1.6;
                margin-bottom: 1rem;
            }

            .summary-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.8rem;
                margin-top: 0.7rem;
            }

            .summary-item {
                background: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 18px;
                padding: 0.85rem 0.95rem;
            }

            .summary-label {
                color: rgba(226, 232, 240, 0.68);
                font-size: 0.75rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-weight: 700;
                margin-bottom: 0.3rem;
            }

            .summary-value {
                color: #ffffff;
                font-size: 1rem;
                font-weight: 700;
            }

            .metric-card {
                background: rgba(255, 255, 255, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 22px;
                padding: 1rem;
                text-align: center;
            }

            .metric-label {
                color: #64748b;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-size: 0.72rem;
                font-weight: 700;
                margin-bottom: 0.35rem;
            }

            .metric-value {
                color: #0f172a;
                font-size: 1.35rem;
                font-weight: 800;
                line-height: 1.2;
            }

            div[data-baseweb="input"],
            div[data-baseweb="select"] > div {
                background: rgba(255, 255, 255, 0.92);
                border-radius: 14px;
            }

            div[data-testid="stForm"] {
                border: none;
                padding: 0;
                background: transparent;
            }

            div[data-testid="stForm"] label {
                font-weight: 600;
                color: #334155;
            }

            .stNumberInput, .stSelectbox, .stTextInput {
                margin-bottom: 0.45rem;
            }

            .stButton button,
            div[data-testid="stFormSubmitButton"] button {
                border-radius: 999px;
                padding: 0.78rem 1.2rem;
                font-weight: 700;
                border: 1px solid rgba(15, 23, 42, 0.06);
                background: linear-gradient(135deg, #0f766e, #0f9b8e);
                color: white;
                box-shadow: 0 12px 24px rgba(15, 118, 110, 0.18);
            }

            .stButton button:hover,
            div[data-testid="stFormSubmitButton"] button:hover {
                border-color: rgba(15, 118, 110, 0.25);
                color: white;
            }

            .secondary-action button {
                background: white !important;
                color: #0f172a !important;
                box-shadow: none !important;
                border: 1px solid rgba(148, 163, 184, 0.22) !important;
            }

            @media (max-width: 1200px) {
                .block-container {
                    max-width: 1060px;
                    padding-top: 2.8rem;
                    padding-left: 1.2rem;
                    padding-right: 1.2rem;
                }

                .top-nav,
                .st-key-top_nav_bar {
                    padding: 0.72rem 1.35rem;
                }

                .st-key-top_nav_bar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {
                    gap: 1.4rem;
                }

                .hero-shell {
                    padding: 1.65rem 1.75rem;
                    margin-bottom: 0.8rem;
                }

                .hero-title {
                    font-size: 2.65rem;
                }

                .surface-card,
                .result-card {
                    padding: 1.2rem 1.25rem;
                    margin-bottom: 0.8rem;
                }

                .mini-grid,
                .feature-grid,
                .insight-grid {
                    gap: 0.75rem;
                }
            }

            @media (max-width: 900px) {
                .block-container {
                    padding-top: 1.75rem;
                    padding-left: 0.85rem;
                    padding-right: 0.85rem;
                    padding-bottom: 1.5rem;
                }

                .top-nav,
                .st-key-top_nav_bar {
                    position: sticky;
                    padding: 0.6rem 0.75rem;
                }

                .top-nav-brand {
                    gap: 0.55rem;
                }

                .top-nav-icon {
                    width: 38px;
                    height: 38px;
                    border-radius: 11px;
                }

                .top-nav-title {
                    font-size: 1rem;
                }

                .top-nav-subtitle {
                    font-size: 0.74rem;
                }

                .st-key-top_nav_bar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {
                    gap: 0.55rem;
                }

                .st-key-top_nav_bar .stButton button {
                    min-height: 34px;
                    padding: 0.34rem 0.55rem;
                    font-size: 0.78rem;
                }

                .hero-shell {
                    padding: 1.2rem 1.25rem;
                    margin-bottom: 0.7rem;
                    border-radius: 22px;
                }

                .hero-title {
                    font-size: 2.15rem;
                }

                .hero-subtitle {
                    font-size: 0.95rem;
                    line-height: 1.55;
                    margin-bottom: 0.85rem;
                }

                .surface-card,
                .result-card,
                .mini-stat,
                .feature-card,
                .insight-card,
                .metric-card,
                .insight-square-card {
                    padding: 0.95rem;
                    border-radius: 18px;
                    margin-bottom: 0.7rem;
                }

                .insight-square-card {
                    min-height: auto;
                }

                .section-title {
                    font-size: 1.08rem;
                }

                .section-subtitle,
                .feature-text,
                .insight-text,
                .body-text {
                    font-size: 0.9rem;
                    line-height: 1.5;
                }

                .result-price {
                    font-size: 2.35rem;
                }

                .mini-grid,
                .feature-grid,
                .insight-grid,
                .summary-grid,
                .flow-card {
                    grid-template-columns: 1fr;
                    gap: 0.65rem;
                }

                .flow-card {
                    padding: 0.95rem;
                }

                .flow-arrow {
                    transform: rotate(90deg);
                    padding: 0;
                }
            }

            @media (max-width: 768px) {
                .block-container {
                    padding-top: 1.1rem;
                    padding-left: 0.55rem;
                    padding-right: 0.55rem;
                }

                .st-key-top_nav_bar [data-testid="stHorizontalBlock"] {
                    gap: 0.35rem;
                }

                .st-key-top_nav_bar [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {
                    gap: 0.3rem;
                    justify-content: flex-start !important;
                }

                .st-key-top_nav_bar .stButton button {
                    min-height: 30px;
                    padding: 0.28rem 0.42rem;
                    font-size: 0.72rem;
                }

                .top-nav-subtitle {
                    display: none;
                }

                .hero-shell {
                    padding: 0.95rem;
                    margin-bottom: 0.55rem;
                }

                .hero-title {
                    font-size: 1.85rem;
                    margin-bottom: 0.35rem;
                }

                .hero-subtitle {
                    font-size: 0.88rem;
                    margin-bottom: 0.65rem;
                }

                .surface-card,
                .result-card,
                .mini-stat,
                .feature-card,
                .insight-card,
                .metric-card,
                .insight-square-card {
                    padding: 0.8rem;
                    margin-bottom: 0.55rem;
                }

                .stButton button,
                div[data-testid="stFormSubmitButton"] button {
                    padding: 0.58rem 0.85rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_logo_data_uri() -> str:
    """Load the local logo image and expose it as a data URI for the header."""
    if not LOGO_PATH.exists():
        return ""

    encoded_logo = base64.b64encode(LOGO_PATH.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded_logo}"


def render_top_nav():
    active_page = st.session_state.get("active_page", "Home")
    logo_src = get_logo_data_uri()

    with st.container(key="top_nav_bar"):
        brand_col, nav_col = st.columns([1.35, 2.65], vertical_alignment="center")

        with brand_col:
            st.markdown(
                f"""
                <div class="top-nav-brand">
                    <div class="top-nav-icon"><img src="{logo_src}" alt="RentAhead logo" /></div>
                    <div>
                        <div class="top-nav-title">{APP_TITLE}</div>
                        <div class="top-nav-subtitle">A London Rent Predictor</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with nav_col:
            nav_cols = st.columns(len(PAGES) + 1, gap="small", vertical_alignment="center")

            for col, page_name in zip(nav_cols, PAGES):
                with col:
                    button_type = "primary" if page_name == active_page else "secondary"
                    st.button(
                        PAGE_LABELS[page_name],
                        key=f"top_nav_{page_name}",
                        width="stretch",
                        type=button_type,
                        on_click=set_page,
                        args=(page_name,),
                    )

            with nav_cols[-1]:
                st.button(
                    "Logout",
                    key="top_nav_logout",
                    width="stretch",
                    type="secondary",
                    on_click=handle_logout_click,
                )


@st.cache_resource
def get_model():
    return load_model()


def initialise_state():
    st.session_state.setdefault("active_page", "Home")
    st.session_state.setdefault("last_prediction", None)
    st.session_state.setdefault("last_prediction_result", None)
    st.session_state.setdefault("last_input_dataframe", None)
    st.session_state.setdefault("last_prediction_summary", None)
    st.session_state.setdefault("supabase_user", None)
    st.session_state.setdefault("supabase_session", None)
    st.session_state.setdefault("supabase_access_token", None)
    st.session_state.setdefault("supabase_refresh_token", None)
    st.session_state.setdefault("sample_toggle", False)
    st.session_state.setdefault("flash_message", None)
    st.session_state.setdefault("flash_level", "success")

    for key, value in DEFAULT_FORM_VALUES.items():
        st.session_state.setdefault(key, value)

    for field, value in SCENARIO_A_DEFAULTS.items():
        st.session_state.setdefault(f"scenario_a_{field}", value)

    for field, value in SCENARIO_B_DEFAULTS.items():
        st.session_state.setdefault(f"scenario_b_{field}", value)

    restore_login_from_stored_tokens()


def set_page(page_name: str):
    st.session_state["active_page"] = page_name


def set_flash_message(message: str, level: str = "success"):
    st.session_state["flash_message"] = message
    st.session_state["flash_level"] = level


def render_flash_message():
    message = st.session_state.get("flash_message")
    if not message:
        return

    level = st.session_state.get("flash_level", "success")
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.success(message)

    st.session_state["flash_message"] = None
    st.session_state["flash_level"] = "success"


def handle_logout_click():
    try:
        sign_out_user()
    except Exception:
        pass
    clear_login_session()
    set_flash_message("Logged out.", "success")


def handle_login_submit():
    email = st.session_state.get("login_email", "")
    password = st.session_state.get("login_password", "")

    try:
        auth_response = sign_in_user(email, password)
        if auth_response.user and auth_response.session:
            save_login_session(auth_response)
            set_flash_message("Logged in successfully.", "success")
        else:
            set_flash_message("Login failed. Please check your email and password.", "error")
    except Exception as error:
        set_flash_message(f"Login failed: {error}", "error")


def set_form_values(values: dict, prefix: str = ""):
    for key, value in values.items():
        st.session_state[f"{prefix}{key}"] = value


def get_query_param_value(key: str):
    value = st.query_params.get(key)
    if isinstance(value, list):
        return value[0] if value else None
    return value


def persist_tokens_to_query_params(access_token: str, refresh_token: str):
    st.query_params[ACCESS_TOKEN_QUERY_KEY] = access_token
    st.query_params[REFRESH_TOKEN_QUERY_KEY] = refresh_token


def clear_persisted_tokens():
    for key in (ACCESS_TOKEN_QUERY_KEY, REFRESH_TOKEN_QUERY_KEY):
        if key in st.query_params:
            del st.query_params[key]


def restore_login_from_stored_tokens():
    if st.session_state.get("supabase_user") is not None:
        return

    access_token = st.session_state.get("supabase_access_token") or get_query_param_value(ACCESS_TOKEN_QUERY_KEY)
    refresh_token = st.session_state.get("supabase_refresh_token") or get_query_param_value(REFRESH_TOKEN_QUERY_KEY)

    if not access_token or not refresh_token or not is_supabase_configured():
        return

    try:
        auth_response = restore_user_session(access_token, refresh_token)
        if auth_response.user and auth_response.session:
            save_login_session(auth_response)
    except Exception:
        clear_login_session()


def save_login_session(auth_response):
    st.session_state["supabase_user"] = auth_response.user
    st.session_state["supabase_session"] = auth_response.session
    access_token = getattr(auth_response.session, "access_token", None)
    refresh_token = getattr(auth_response.session, "refresh_token", None)

    if access_token and refresh_token:
        st.session_state["supabase_access_token"] = access_token
        st.session_state["supabase_refresh_token"] = refresh_token
        persist_tokens_to_query_params(access_token, refresh_token)


def clear_login_session():
    st.session_state["supabase_user"] = None
    st.session_state["supabase_session"] = None
    st.session_state["supabase_access_token"] = None
    st.session_state["supabase_refresh_token"] = None
    st.session_state["last_prediction"] = None
    st.session_state["last_prediction_result"] = None
    st.session_state["last_input_dataframe"] = None
    st.session_state["last_prediction_summary"] = None
    st.session_state["active_page"] = "Home"
    clear_persisted_tokens()


def get_logged_in_user_id() -> str:
    user = get_current_user()
    return getattr(user, "id", "") if user else ""


def render_auth_page():
    render_flash_message()
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">Log in or create an account to estimate and compare London rental prices using machine learning</div>
            <div class="mini-grid">
                <div class="mini-stat">
                    <div class="mini-stat-label">Predict</div>
                    <div class="mini-stat-value">Generate a rental prediction by inputting your desired property features</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-label">Compare</div>
                    <div class="mini-stat-value">Explore how changing certain features changes the value of rent</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-label">Understand</div>
                    <div class="mini-stat-value">Gain insight into the factors that the rental prediction are based upon</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_supabase_configured():
        st.error(
            "Supabase is not configured yet. Add your project URL and anon/publishable key in "
            "`supabase_config.py`, then rerun the app."
        )
        return

    auth_col, info_col = st.columns([1, 1], gap="large")

    with auth_col:
        st.markdown('<div class="surface-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Account</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Welcome to RentAhead</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Please log in or sign up to start predicting</div>',
            unsafe_allow_html=True,
        )

        login_tab, signup_tab = st.tabs(["Login", "Sign up"])

        with login_tab:
            with st.form("login_form"):
                st.text_input("Email", key="login_email")
                st.text_input("Password", type="password", key="login_password")
                st.form_submit_button("Login", width="stretch", on_click=handle_login_submit)

        with signup_tab:
            with st.form("signup_form"):
                email = st.text_input("Email", key="signup_email")
                password = st.text_input("Password", type="password", key="signup_password")
                submitted = st.form_submit_button("Create account", width="stretch")

            if submitted:
                try:
                    auth_response = sign_up_user(email, password)
                    if auth_response.user:
                        if auth_response.session:
                            save_login_session(auth_response)
                            st.success("Account created and logged in.")
                        else:
                            st.success("Account created. Please check your email if confirmation is enabled.")
                    else:
                        st.error("Sign up failed. Please try again.")
                except Exception as error:
                    st.error(f"Sign up failed: {error}")

        st.markdown("</div>", unsafe_allow_html=True)

    with info_col:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-label">Why log in?</div>
                <div class="section-title">Save predictions across sessions</div>
                <div class="body-text">
                    By logging in you will be able to save any predicted rental estimates that you wish to and review them later at any time on your Saved page.
                    </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_property_form_fields(prefix: str = "", compact_title: Optional[str] = None):
    if compact_title:
        st.markdown(f"##### {compact_title}")

    profile_col1, profile_col2 = st.columns(2)
    with profile_col1:
        st.number_input(
            "Bedrooms",
            min_value=0,
            max_value=10,
            step=1,
            key=f"{prefix}bedrooms",
        )
        st.selectbox(
            "Property type",
            PROPERTY_TYPE_OPTIONS,
            key=f"{prefix}property_type",
        )
        st.text_input(
            "Outward Postcode (e.g. SW11, E14)",
            key=f"{prefix}location_code",
            help="You can enter a full postcode such as SW11 2AB. The app will convert it to the outward postcode automatically.",
        )

    with profile_col2:
        st.number_input(
            "Bathrooms",
            min_value=0,
            max_value=10,
            step=1,
            key=f"{prefix}bathrooms",
        )
        st.selectbox(
            "Furnishing",
            FURNISH_TYPE_OPTIONS,
            key=f"{prefix}furnish_type",
        )
        st.selectbox(
            "Let type",
            LET_TYPE_OPTIONS,
            key=f"{prefix}let_type",
        )


def build_dataframe_from_state(prefix: str = "") -> pd.DataFrame:
    return build_input_dataframe(
        bedrooms=st.session_state[f"{prefix}bedrooms"],
        bathrooms=st.session_state[f"{prefix}bathrooms"],
        property_type=st.session_state[f"{prefix}property_type"],
        furnish_type=st.session_state[f"{prefix}furnish_type"],
        let_type=st.session_state[f"{prefix}let_type"],
        location_code=st.session_state[f"{prefix}location_code"],
    )


def run_prediction(input_dataframe: pd.DataFrame) -> dict:
    model = get_model()
    prediction_result = make_prediction(model=model, input_dataframe=input_dataframe)
    prediction_result["amount"] = max(float(prediction_result["amount"]), 0.0)
    return prediction_result


def get_summary_from_state(prefix: str = "") -> dict:
    return {
        "Area / code": normalise_location_code(st.session_state.get(f"{prefix}location_code", "")) or "Not provided",
        "Property type": st.session_state.get(f"{prefix}property_type", "Not provided"),
        "Beds / baths": f"{st.session_state.get(f'{prefix}bedrooms', 0)} bed, {st.session_state.get(f'{prefix}bathrooms', 0)} bath",
        "Listing setup": f"{st.session_state.get(f'{prefix}furnish_type', 'Unknown')} • {st.session_state.get(f'{prefix}let_type', 'Unknown')}",
    }


def build_prediction_payload(predicted_rent: float) -> dict:
    """Build a Supabase row from the current prediction form values."""
    input_dataframe = st.session_state.get("last_input_dataframe")
    input_row = input_dataframe.iloc[0] if input_dataframe is not None else None
    return {
        "user_id": get_logged_in_user_id(),
        "predicted_rent": float(predicted_rent),
        "bedrooms": int(st.session_state["bedrooms"]),
        "bathrooms": int(st.session_state["bathrooms"]),
        "property_type": st.session_state["property_type"],
        "furnish_type": st.session_state["furnish_type"],
        "let_type": st.session_state["let_type"],
        "location_code": (
            str(input_row["location_code"])
            if input_row is not None
            else normalise_location_code(st.session_state["location_code"])
        ),
        "avg_distance_to_nearest_station": (
            float(input_row["avg_distance_to_nearest_station"])
            if input_row is not None and pd.notna(input_row["avg_distance_to_nearest_station"])
            else None
        ),
        "nearest_station_count": (
            int(input_row["nearest_station_count"])
            if input_row is not None and pd.notna(input_row["nearest_station_count"])
            else None
        ),
    }

def render_result_card(prediction_result: Optional[dict], summary: Optional[dict] = None):
    if prediction_result is None or summary is None:
        st.markdown(
            """
            <div class="result-card">
                <div class="result-kicker">Rental estimate preview</div>
                <div class="result-price">£--</div>
                <div class="result-description">
                    Your rent estimate will appear here after submitting your chosen property details.
                </div>
                <div class="summary-grid">
                    <div class="summary-item">
                        <div class="summary-label">Area / code</div>
                        <div class="summary-value">----</div>
                    </div>
                    <div class="summary-item">
                        <div class="summary-label">Property type</div>
                        <div class="summary-value">----</div>
                    </div>
                    <div class="summary-item">
                        <div class="summary-label">Beds / baths</div>
                        <div class="summary-value">----</div>
                    </div>
                    <div class="summary-item">
                        <div class="summary-label">Furnishing and Let type</div>
                        <div class="summary-value">----</div>
                    </div>
                    <div class="summary-item">
                        <div class="summary-label">Nearby stations</div>
                        <div class="summary-value">----</div>
                    </div>
                    <div class="summary-item">
                        <div class="summary-label">Average station distance</div>
                        <div class="summary-value">----</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    prediction_label = prediction_result.get("label", "Estimated Monthly Rent")
    prediction_amount = float(prediction_result.get("amount", 0.0))
    description = (
        "Estimated using a trained TabPFN model with property details and "
        "postcode based location features."
        if prediction_result.get("source") == "ml"
        else "This postcode is valid, but there was not enough training data available. A fallback estimate based on ONS median rental data has been used instead."
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-kicker">{prediction_label}</div>
            <div class="result-price">£{prediction_amount:,.0f}</div>
            <div class="result-description">
                {description}
            </div>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-label">Area / code</div>
                    <div class="summary-value">{summary["Area / code"]}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Property type</div>
                    <div class="summary-value">{summary["Property type"]}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Beds / baths</div>
                    <div class="summary-value">{summary["Beds / baths"]}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Furnishing and Let type</div>
                    <div class="summary-value">{summary["Listing setup"]}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Nearby stations</div>
                    <div class="summary-value">{summary["Nearby stations"]}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Average station distance</div>
                    <div class="summary-value">{summary["Average station distance"]}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_page():
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">{APP_SUBTITLE}</div>
            <div class="mini-grid">
                <div class="mini-stat">
                    <div class="mini-stat-label">Predict</div>
                    <div class="mini-stat-value">Generate a rental prediction by inputting your desired property features</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-label">Compare</div>
                    <div class="mini-stat-value">Explore how changing certain features changes the value of rent</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-label">Understand</div>
                    <div class="mini-stat-value">Gain insight into the factors that the rental prediction are based upon</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_left, cta_mid, cta_right = st.columns([1, 1.35, 1])
    with cta_mid:
        st.button(
            "Start Predicting Rent",
            width="stretch",
            type="primary",
            on_click=set_page,
            args=("Predict Rent",),
        )

    st.markdown("### How it works")
    step_cols = st.columns(3)
    for col, (number, title, text) in zip(step_cols, HOME_STEPS):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-label">Step {number}</div>
                    <div class="feature-title">{title}</div>
                    <p class="feature-text">{text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Why use this tool?")
    why_cols = st.columns(3)
    for col, (title, text) in zip(why_cols, WHY_USE_POINTS):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-label">Why it helps</div>
                    <div class="feature-title">{title}</div>
                    <p class="feature-text">{text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_predict_page():
    form_col, result_col = st.columns([1.06, 0.94], gap="large")

    with form_col:
        st.markdown('<div class="surface-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Predict Rent</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Enter a property profile</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">To estimate monthly rent, use the form below. Location-based details, like the number of nearby stations, are retrieved using the validated outward postcode where available.</div>',
            unsafe_allow_html=True,
        )

        sample_col, reset_col = st.columns(2)
        with sample_col:
            if st.button("Use Sample Property", width="stretch", key="predict_sample"):
                st.session_state["sample_toggle"] = not st.session_state["sample_toggle"]
                sample_values = (
                    SAMPLE_PROPERTY_A_VALUES
                    if st.session_state["sample_toggle"]
                    else SAMPLE_PROPERTY_B_VALUES
                )
                set_form_values(sample_values)
                st.session_state["last_prediction"] = None
                st.session_state["last_prediction_result"] = None
                st.session_state["last_input_dataframe"] = None
                st.session_state["last_prediction_summary"] = None
        with reset_col:
            if st.button("Reset Inputs", width="stretch", key="predict_reset"):
                set_form_values(DEFAULT_FORM_VALUES)
                st.session_state["sample_toggle"] = False
                st.session_state["last_prediction"] = None
                st.session_state["last_prediction_result"] = None
                st.session_state["last_input_dataframe"] = None
                st.session_state["last_prediction_summary"] = None

        with st.form("rent_prediction_form", clear_on_submit=False):
            render_property_form_fields()
            submitted = st.form_submit_button("Predict Rent", width="stretch")

        st.markdown("</div>", unsafe_allow_html=True)

        if submitted:
            try:
                input_dataframe = build_dataframe_from_state()
                with st.spinner("Generating rent estimate..."):
                    prediction_result = run_prediction(input_dataframe)
                summary = get_summary_from_state()
                summary["Area / code"] = prediction_result["location_code"]
                derived_row = prediction_result["input_dataframe"].iloc[0]
                summary["Nearby stations"] = (
                    str(int(derived_row["nearest_station_count"]))
                    if pd.notna(derived_row["nearest_station_count"])
                    else "Not available"
                )
                summary["Average station distance"] = (
                    f'{float(derived_row["avg_distance_to_nearest_station"]):.2f} km'
                    if pd.notna(derived_row["avg_distance_to_nearest_station"])
                    else "Not available"
                )
                st.session_state["last_prediction"] = prediction_result["amount"]
                st.session_state["last_prediction_result"] = prediction_result
                st.session_state["last_input_dataframe"] = prediction_result["input_dataframe"].copy()
                st.session_state["last_prediction_summary"] = summary
            except ValueError as error:
                st.session_state["last_prediction"] = None
                st.session_state["last_prediction_result"] = None
                st.session_state["last_input_dataframe"] = None
                st.session_state["last_prediction_summary"] = None
                st.error(str(error))

    with result_col:
        render_result_card(
            st.session_state.get("last_prediction_result"),
            st.session_state.get("last_prediction_summary"),
        )

        if st.session_state.get("last_prediction") is not None:
            save_col, info_col = st.columns([1, 1.2])
            with save_col:
                if st.button("Save Prediction", width="stretch", key="save_prediction_main"):
                    try:
                        prediction_payload = build_prediction_payload(st.session_state["last_prediction"])
                        save_prediction_to_supabase(prediction_payload)
                        st.success("Prediction saved to your account.")
                    except Exception as error:
                        st.error(f"Could not save prediction: {error}")
            with info_col:
                st.caption(
                    "This estimate is meant to serve as a guide. Ultimately rent may vary depending on location, amenities, market conditions and many other factors."
                )


def render_compare_page():
    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Compare Properties</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Test two property configurations side by side</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Compare the predicted monthly rents, and see the difference over both monthly and annual timeframes.</div>',
        unsafe_allow_html=True,
    )

    with st.form("compare_form", clear_on_submit=False):
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("##### Property A")
            render_property_form_fields(prefix="scenario_a_")
        with col_b:
            st.markdown("##### Property B")
            render_property_form_fields(prefix="scenario_b_")

        compare_submitted = st.form_submit_button("Compare Properties", width="stretch")

    st.markdown("</div>", unsafe_allow_html=True)

    if compare_submitted:
        try:
            df_a = build_dataframe_from_state("scenario_a_")
            df_b = build_dataframe_from_state("scenario_b_")
            with st.spinner("Comparing properties..."):
                result_a = run_prediction(df_a)
                result_b = run_prediction(df_b)
        except ValueError as error:
            st.error(str(error))
            return

        pred_a = result_a["amount"]
        pred_b = result_b["amount"]
        diff_monthly = pred_b - pred_a
        diff_annual = diff_monthly * 12

        result_cols = st.columns(3)
        metrics = [
            ("Property A", f"£{pred_a:,.0f}"),
            ("Property B", f"£{pred_b:,.0f}"),
            ("Monthly difference", f"£{diff_monthly:,.0f}"),
        ]
        for col, (label, value) in zip(result_cols, metrics):
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        extra_col1, extra_col2 = st.columns([1, 1])
        with extra_col1:
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="section-label">Annual difference</div>
                    <div class="section-title">£{diff_annual:,.0f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with extra_col2:
            winning_label = "Property B" if pred_b >= pred_a else "Property A"
            st.markdown(
                f"""
                <div class="surface-card">
                    <div class="section-label">More expensive</div>
                    <div class="section-title">{winning_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if result_a["source"] == "ons" or result_b["source"] == "ons":
            st.info(
                "One or more scenarios used the ONS Area Median fallback because limited machine-learning training data was available for that area postcode."
            )


def render_insights_page():
    st.markdown("## What shapes the rent estimate?")
    st.write(
        "RentAhead uses property and location features to estimate monthly rent. "
        "This page explains what factors influence the prediction and how to interpret the results."
    )

    st.markdown("### Key rent factors")
    factor_rows = [
        FEATURE_EXPLANATIONS[0:4],
        FEATURE_EXPLANATIONS[4:8],
    ]

    for row in factor_rows:
        cols = st.columns(4)
        for col, (title, description) in zip(cols, row):
            with col:
                st.markdown(
                    f"""
                    <div class="insight-card">
                        <div class="insight-title">{title}</div>
                        <p class="insight-text">{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    guidance_col, meaning_col = st.columns(2, gap="small")

    with guidance_col:
        usage_items = "".join(f"<li>{tip}</li>" for tip in INSIGHT_USAGE_TIPS)
        st.markdown(
            f"""
            <div class="insight-square-card">
                <div class="insight-label">User guidance</div>
                <div class="insight-title">How to use this tool well</div>
                <ul class="insight-list">
                    {usage_items}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with meaning_col:
        limitation_items = "".join(f"<li>{limitation}</li>" for limitation in ESTIMATE_LIMITATIONS)
        st.markdown(
            f"""
            <div class="insight-square-card">
                <div class="insight-label">Interpretation</div>
                <div class="insight-title">What this estimate means</div>
                <ul class="insight-list">
                    {limitation_items}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

def render_saved_predictions_page():
    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Saved Predictions</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Review saved estimates</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    user_id = get_logged_in_user_id()
    if not user_id:
        st.info("Please log in to view saved predictions.")
        return

    try:
        response = fetch_saved_predictions(user_id)
        saved_predictions = response.data or []
    except Exception as error:
        st.error(f"Could not load saved predictions: {error}")
        return

    if not saved_predictions:
        st.info("No saved predictions yet. Generate a prediction on the Predict Rent page and save it.")
        return

    for index, record in enumerate(saved_predictions, start=1):
        prediction_id = record.get("id")
        created_at = record.get("created_at", "Unknown date")
        predicted_rent = float(record.get("predicted_rent") or 0)
        bedrooms = record.get("bedrooms", "Unknown")
        bathrooms = record.get("bathrooms", "Unknown")
        property_type = record.get("property_type", "Unknown")
        furnish_type = record.get("furnish_type", "Unknown")
        let_type = record.get("let_type", "Unknown")
        location_code = record.get("location_code", "Unknown")
        station_distance = record.get("avg_distance_to_nearest_station", "Unknown")
        station_count = record.get("nearest_station_count", "Unknown")

        st.markdown(
            f"""
            <div class="surface-card">
                <div class="section-label">Saved item {index}</div>
                <div class="section-title">£{predicted_rent:,.0f} per month</div>
                <div class="body-text">
                    {property_type} • {bedrooms} bed, {bathrooms} bath • {furnish_type} • {let_type}<br/>
                    Area / code: {location_code}<br/>
                    Station distance: {station_distance} km • Nearby stations: {station_count}<br/>
                    Saved: {created_at}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if prediction_id and st.button("Delete prediction", key=f"delete_saved_{prediction_id}"):
            try:
                delete_saved_prediction(prediction_id, user_id)
                st.success("Prediction deleted.")
            except Exception as error:
                st.error(f"Could not delete prediction: {error}")


def main():
    apply_custom_styling()
    initialise_state()

    if get_current_user() is None:
        render_auth_page()
        return

    render_top_nav()

    current_page = st.session_state["active_page"]

    try:
        if current_page == "Home":
            render_home_page()
        elif current_page == "Predict Rent":
            render_predict_page()
        elif current_page == "Compare Scenarios":
            render_compare_page()
        elif current_page == "Insights":
            render_insights_page()
        elif current_page == "Saved Predictions":
            render_saved_predictions_page()
    except FileNotFoundError as error:
        st.error(
            f"TabPFN training data not found. Please keep `{MODEL_FILE_NAME}` available for model loading. Details: {error}"
        )
    except Exception as error:
        st.error(f"The app ran into an error. Please review your inputs and model files. Details: {error}")


if __name__ == "__main__":
    main()
