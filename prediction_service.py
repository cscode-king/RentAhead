import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tabpfn_model import DEFAULT_INPUT_FEATURES, load_tabpfn_model


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "data" / "cleaned_data.csv"
ONS_LOOKUP_PATH = BASE_DIR / "ons_lookup.csv"
INVALID_POSTCODE_MESSAGE = "Please enter a valid London outward postcode (e.g. SW11, E14)."
POSTCODE_OUTWARD_RE = re.compile(r"^\s*([A-Z]{1,2}\d[A-Z\d]?)", re.IGNORECASE)
FULL_POSTCODE_RE = re.compile(
    r"^\s*([A-Z]{1,2}\d[A-Z\d]?)\s*\d[A-Z]{2}\s*$",
    re.IGNORECASE,
)
BEDROOM_CATEGORY_VALUES = {
    "Studio": 0,
    "One Bedroom": 1,
    "Two Bedrooms": 2,
    "Three Bedrooms": 3,
    "Four or More Bedrooms": 4,
}


@lru_cache(maxsize=1)
def load_cleaned_training_data() -> pd.DataFrame:
    """Load and normalize the cleaned ML training dataset once."""
    dataframe = pd.read_csv(MODEL_PATH).copy()
    dataframe["location_code"] = (
        dataframe["location_code"].fillna("").astype(str).map(normalise_location_code)
    )
    dataframe["BEDROOMS"] = pd.to_numeric(dataframe["BEDROOMS"], errors="coerce")
    dataframe["BATHROOMS"] = pd.to_numeric(dataframe["BATHROOMS"], errors="coerce")
    dataframe["avg_distance_to_nearest_station"] = pd.to_numeric(
        dataframe["avg_distance_to_nearest_station"], errors="coerce"
    )
    dataframe["nearest_station_count"] = pd.to_numeric(
        dataframe["nearest_station_count"], errors="coerce"
    )
    return dataframe


@lru_cache(maxsize=1)
def load_ons_lookup() -> pd.DataFrame:
    """Load and normalize the authoritative ONS postcode-district lookup."""
    dataframe = pd.read_csv(ONS_LOOKUP_PATH).copy()
    dataframe["postcode_district"] = (
        dataframe["postcode_district"].fillna("").astype(str).map(normalise_location_code)
    )
    dataframe["ons_median_rent"] = pd.to_numeric(dataframe["ons_median_rent"], errors="coerce")
    return dataframe.dropna(subset=["postcode_district", "bedroom_category", "ons_median_rent"])


@lru_cache(maxsize=1)
def get_cleaned_location_profiles() -> pd.DataFrame:
    """
    Build postcode-level geographic feature averages from the cleaned dataset.

    These averages let users enter only the outward postcode while the app
    derives backend station features automatically.
    """
    dataframe = load_cleaned_training_data()
    usable_rows = dataframe[
        dataframe["location_code"].ne("")
        & dataframe["location_code"].ne("UNKNOWN")
        & dataframe["avg_distance_to_nearest_station"].notna()
        & dataframe["nearest_station_count"].notna()
    ]

    grouped = usable_rows.groupby("location_code", as_index=False).agg(
        avg_distance_to_nearest_station=("avg_distance_to_nearest_station", "mean"),
        nearest_station_count=("nearest_station_count", "mean"),
        training_row_count=("location_code", "size"),
    )
    grouped["nearest_station_count"] = grouped["nearest_station_count"].round().clip(lower=0)
    return grouped


def load_model(model_path: Path = MODEL_PATH):
    """
    Load the active prediction model.

    The `model_path` argument is kept only for interface compatibility with
    the existing app code. The active backend now comes from `tabpfn_model.py`.
    """
    return load_tabpfn_model()


def normalise_location_code(location_code: str) -> str:
    """Convert full postcodes or messy input into a clean outward postcode."""
    if not location_code:
        return ""

    raw_value = str(location_code).strip().upper()
    full_postcode_match = FULL_POSTCODE_RE.match(raw_value)
    if full_postcode_match:
        return full_postcode_match.group(1)

    compact = re.sub(r"\s+", "", raw_value)
    compact_full_match = FULL_POSTCODE_RE.match(compact)
    if compact_full_match:
        return compact_full_match.group(1)

    match = POSTCODE_OUTWARD_RE.match(compact)
    if match:
        return match.group(1)

    return compact


def postcode_exists_in_ons_lookup(location_code: str) -> bool:
    cleaned_location_code = normalise_location_code(location_code)
    if not cleaned_location_code:
        return False

    ons_lookup = load_ons_lookup()
    return bool((ons_lookup["postcode_district"] == cleaned_location_code).any())


def get_ml_location_profile(location_code: str):
    """Return postcode-level hidden geographic features when ML data exists."""
    cleaned_location_code = normalise_location_code(location_code)
    location_profiles = get_cleaned_location_profiles()
    matches = location_profiles[location_profiles["location_code"] == cleaned_location_code]
    if matches.empty:
        return None

    row = matches.iloc[0]
    return {
        "location_code": cleaned_location_code,
        "avg_distance_to_nearest_station": float(row["avg_distance_to_nearest_station"]),
        "nearest_station_count": int(row["nearest_station_count"]),
        "training_row_count": int(row["training_row_count"]),
    }


def get_bedroom_category(bedrooms: float) -> str:
    bedroom_count = int(round(float(bedrooms)))
    if bedroom_count <= 0:
        return "Studio"
    if bedroom_count == 1:
        return "One Bedroom"
    if bedroom_count == 2:
        return "Two Bedrooms"
    if bedroom_count == 3:
        return "Three Bedrooms"
    return "Four or More Bedrooms"


def get_ons_fallback_estimate(location_code: str, bedrooms: float):
    """Return the exact or nearest available ONS district-bedroom estimate."""
    cleaned_location_code = normalise_location_code(location_code)
    district_rows = load_ons_lookup()
    district_rows = district_rows[district_rows["postcode_district"] == cleaned_location_code].copy()
    if district_rows.empty:
        raise ValueError(INVALID_POSTCODE_MESSAGE)

    requested_category = get_bedroom_category(bedrooms)
    exact_match = district_rows[district_rows["bedroom_category"] == requested_category]
    if not exact_match.empty:
        row = exact_match.iloc[0]
        return {
            "amount": float(row["ons_median_rent"]),
            "bedroom_category": str(row["bedroom_category"]),
        }

    district_rows["bedroom_value"] = district_rows["bedroom_category"].map(BEDROOM_CATEGORY_VALUES)
    requested_value = BEDROOM_CATEGORY_VALUES[requested_category]
    district_rows["distance_from_requested"] = (district_rows["bedroom_value"] - requested_value).abs()
    row = district_rows.sort_values(
        by=["distance_from_requested", "bedroom_value"],
        ascending=[True, True],
    ).iloc[0]
    return {
        "amount": float(row["ons_median_rent"]),
        "bedroom_category": str(row["bedroom_category"]),
    }


def build_input_dataframe(
    bedrooms,
    bathrooms,
    property_type,
    furnish_type,
    let_type,
    location_code,
    avg_distance_to_nearest_station=None,
    nearest_station_count=None,
):
    """
    Convert user input into a one-row DataFrame for prediction.
    """
    cleaned_location_code = normalise_location_code(location_code)

    input_row = {
        "BEDROOMS": float(bedrooms),
        "BATHROOMS": float(bathrooms),
        "avg_distance_to_nearest_station": (
            float(avg_distance_to_nearest_station)
            if avg_distance_to_nearest_station is not None
            else np.nan
        ),
        "nearest_station_count": (
            int(nearest_station_count) if nearest_station_count is not None else np.nan
        ),
        "PROPERTY TYPE": property_type,
        "Furnish Type": furnish_type,
        "Let type": let_type,
        "location_code": cleaned_location_code,
    }

    return pd.DataFrame([input_row])


def align_features_for_model(model, input_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Select and order features to match the active model."""
    feature_names = getattr(model, "feature_names_in_", None)
    ordered_features = list(feature_names) if feature_names is not None else DEFAULT_INPUT_FEATURES

    missing_features = [name for name in ordered_features if name not in input_dataframe.columns]
    if missing_features:
        raise ValueError(
            "Prediction input is missing required features: "
            + ", ".join(missing_features)
        )

    return input_dataframe.loc[:, ordered_features]


def make_prediction(model, input_dataframe: pd.DataFrame) -> dict:
    """
    Run prediction and return either a full ML estimate or an ONS fallback.
    """
    if model is None:
        raise ValueError("Model could not be loaded.")

    working_input = input_dataframe.copy()
    location_code = normalise_location_code(working_input.iloc[0]["location_code"])
    bedrooms = float(working_input.iloc[0]["BEDROOMS"])

    if not postcode_exists_in_ons_lookup(location_code):
        raise ValueError(INVALID_POSTCODE_MESSAGE)

    ml_location_profile = get_ml_location_profile(location_code)

    # Primary branch: it uses the full TabPFN prediction when ML data for that postcode
    # exists, filling the stations info for it too
    if ml_location_profile is not None:
        working_input.loc[:, "location_code"] = location_code
        working_input.loc[:, "avg_distance_to_nearest_station"] = ml_location_profile[
            "avg_distance_to_nearest_station"
        ]
        working_input.loc[:, "nearest_station_count"] = ml_location_profile[
            "nearest_station_count"
        ]

        aligned_input = align_features_for_model(model, working_input)
        prediction = model.predict(aligned_input)
        amount = float(prediction.iloc[0] if hasattr(prediction, "iloc") else prediction[0])
        return {
            "amount": amount,
            "source": "ml",
            "label": "Predicted Monthly Rent",
            "note": None,
            "location_code": location_code,
            "bedroom_category_used": None,
            "input_dataframe": working_input.copy(),
        }

    # Fallback branch: postcode is real according to ONS, but no usable ML
    # district profile was available, so return an ONS district-bedroom median.
    ons_estimate = get_ons_fallback_estimate(location_code, bedrooms)
    working_input.loc[:, "location_code"] = location_code
    return {
        "amount": float(ons_estimate["amount"]),
        "source": "ons",
        "label": "Estimated Monthly Rent (Area Median)",
        "note": None,
        "location_code": location_code,
        "bedroom_category_used": ons_estimate["bedroom_category"],
        "input_dataframe": working_input.copy(),
    }
