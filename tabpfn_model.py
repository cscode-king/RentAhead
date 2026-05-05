import os
import site
import sys
import tempfile
from importlib import import_module
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_data.csv"
ENV_PATH = BASE_DIR / ".env"
DEFAULT_INPUT_FEATURES = [
    "Let type",
    "Furnish Type",
    "PROPERTY TYPE",
    "BEDROOMS",
    "BATHROOMS",
    "avg_distance_to_nearest_station",
    "nearest_station_count",
    "location_code",
]


def _load_dotenv() -> None:
    """Populate environment variables from a local `.env` file if present."""
    if not ENV_PATH.exists():
        return

    for raw_line in ENV_PATH.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def _load_tabpfn_client():
    """
    Import `tabpfn_client` from the active environment, user site-packages,
    or the local project venv when Streamlit is launched from a different
    interpreter than the one used for package installation.
    """
    try:
        tabpfn_client = import_module("tabpfn_client")
        _configure_tabpfn_client_cache()
        return tabpfn_client
    except ModuleNotFoundError:
        candidate_paths = []

        try:
            candidate_paths.append(site.getusersitepackages())
        except Exception:
            pass

        venv_lib = BASE_DIR / ".venv" / "lib"
        if venv_lib.exists():
            for python_dir in sorted(venv_lib.glob("python*/site-packages")):
                candidate_paths.append(str(python_dir))

        for candidate in candidate_paths:
            if candidate and candidate not in sys.path:
                sys.path.append(candidate)

        tabpfn_client = import_module("tabpfn_client")
        _configure_tabpfn_client_cache()
        return tabpfn_client


def _configure_tabpfn_client_cache() -> None:
    """Redirect TabPFN client token cache to a writable runtime directory."""
    cache_dir = Path(tempfile.gettempdir()) / "tabpfn_client"

    try:
        constants = import_module("tabpfn_client.constants")
        constants.CACHE_DIR = cache_dir

        service_wrapper = import_module("tabpfn_client.service_wrapper")
        service_wrapper.CACHE_DIR = cache_dir
        service_wrapper.UserAuthenticationClient.CACHED_TOKEN_FILE = cache_dir / "config"

        config = import_module("tabpfn_client.config")
        config.CACHE_DIR = cache_dir
    except Exception:
        pass


def _get_tabpfn_token() -> str:
    """Read the TabPFN API token from env vars, `.env`, or Streamlit secrets."""
    _load_dotenv()

    token = os.getenv("TABPFN_TOKEN")
    if token:
        return token

    try:
        token = st.secrets["TABPFN_TOKEN"]
    except Exception:
        token = None

    if token:
        return token

    raise RuntimeError(
        "TabPFN token not found. Set TABPFN_TOKEN as an environment variable, "
        "add it to `.env`, or add it to Streamlit secrets."
    )


@st.cache_data
def load_training_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned training dataset used for TabPFN."""
    return pd.read_csv(data_path)


def train_tabpfn(df, input_features):
    tabpfn_client = _load_tabpfn_client()
    TabPFNRegressor = tabpfn_client.TabPFNRegressor
    tabpfn_client.set_access_token(_get_tabpfn_token())

    X = df[input_features].copy()
    y = df["rent"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = TabPFNRegressor()
    model.fit(X_train, y_train)

    return model


@st.cache_resource
def load_tabpfn_model(df=None, input_features=None):
    """
    Train the TabPFN model once per Streamlit resource cache and reuse it.
    """
    training_df = df if df is not None else load_training_data()
    features = input_features if input_features is not None else DEFAULT_INPUT_FEATURES
    return train_tabpfn(training_df, features)
