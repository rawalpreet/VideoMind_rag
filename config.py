import os
import streamlit as st

# Prefer Streamlit Secrets (for cloud deployment), then env var, then fallback
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")