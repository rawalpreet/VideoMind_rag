from importlib.util import find_spec
import os
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

load_dotenv()

MAX_UPLOAD_SIZE_MB = 50
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
CHAT_TIMEOUT_SECONDS = 30
SESSION_TTL_SECONDS = 2 * 60 * 60
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def _streamlit_secret(name):
    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


def get_gemini_api_key():
    api_key = os.environ.get("GEMINI_API_KEY") or _streamlit_secret("GEMINI_API_KEY")
    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError(
            "Set GEMINI_API_KEY in the environment or Streamlit secrets before using Gemini."
        )
    return api_key.strip()


def get_gemini_model():
    for candidate in (os.environ.get("GEMINI_MODEL"), _streamlit_secret("GEMINI_MODEL")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return DEFAULT_GEMINI_MODEL


def get_app_password():
    for candidate in (os.environ.get("APP_PASSWORD"), _streamlit_secret("APP_PASSWORD")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def is_local_whisper_enabled():
    enabled = os.environ.get("ENABLE_LOCAL_WHISPER")
    if enabled is None:
        enabled = _streamlit_secret("ENABLE_LOCAL_WHISPER")
    if enabled is None:
        return False
    if isinstance(enabled, bool):
        return enabled

    value = str(enabled).strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise RuntimeError("ENABLE_LOCAL_WHISPER must be true or false.")


def is_local_whisper_available():
    if not is_local_whisper_enabled():
        return False

    spec = find_spec("whisper")
    return spec is not None and spec.origin is not None and spec.loader is not None
