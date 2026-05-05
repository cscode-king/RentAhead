import streamlit as st
from supabase import create_client

from supabase_config import SUPABASE_KEY, SUPABASE_URL


SAVED_PREDICTIONS_TABLE = "saved_predictions"


def is_supabase_configured() -> bool:
    """Return True once the placeholder config values have been replaced."""
    return (
        SUPABASE_URL not in ("", "YOUR_PROJECT_URL")
        and SUPABASE_KEY not in ("", "YOUR_ANON_OR_PUBLISHABLE_KEY")
    )


@st.cache_resource
def get_supabase():
    """Create the Supabase client using the public anon/publishable key."""
    return create_client(SUPABASE_URL, SUPABASE_KEY)


def restore_supabase_session():
    """Reconnect the Supabase client to the user's stored auth session."""
    access_token = st.session_state.get("supabase_access_token")
    refresh_token = st.session_state.get("supabase_refresh_token")

    if not access_token or not refresh_token:
        return None

    supabase = get_supabase()
    supabase.auth.set_session(access_token, refresh_token)
    return supabase


def restore_user_session(access_token: str, refresh_token: str):
    """Restore a Supabase auth session from stored access/refresh tokens."""
    supabase = get_supabase()
    return supabase.auth.set_session(access_token, refresh_token)


def sign_up_user(email: str, password: str):
    supabase = get_supabase()
    return supabase.auth.sign_up({"email": email, "password": password})


def sign_in_user(email: str, password: str):
    supabase = get_supabase()
    return supabase.auth.sign_in_with_password({"email": email, "password": password})


def sign_out_user():
    supabase = restore_supabase_session() or get_supabase()
    return supabase.auth.sign_out()


def get_current_user():
    return st.session_state.get("supabase_user")


def save_prediction_to_supabase(prediction_data: dict):
    supabase = restore_supabase_session()
    if supabase is None:
        raise RuntimeError("You must be logged in to save predictions.")

    return supabase.table(SAVED_PREDICTIONS_TABLE).insert(prediction_data).execute()


def fetch_saved_predictions(user_id: str):
    supabase = restore_supabase_session()
    if supabase is None:
        raise RuntimeError("You must be logged in to view saved predictions.")

    return (
        supabase.table(SAVED_PREDICTIONS_TABLE)
        .select("*")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )


def delete_saved_prediction(prediction_id: str, user_id: str):
    supabase = restore_supabase_session()
    if supabase is None:
        raise RuntimeError("You must be logged in to delete predictions.")

    return (
        supabase.table(SAVED_PREDICTIONS_TABLE)
        .delete()
        .eq("id", prediction_id)
        .eq("user_id", user_id)
        .execute()
    )
