import html
import os
import time
import uuid
import json
import streamlit as st

import auth
from config import (
    CHAT_TIMEOUT_SECONDS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    SESSION_TTL_SECONDS,
    get_app_password,
    get_gemini_model,
    is_local_whisper_available,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VideoMind AI – RAG Agent",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",
)

SESSION_CLEANUP_INTERVAL_SECONDS = 10 * 60


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, .stApp {
    font-family: 'Inter', sans-serif;
    overflow-x: hidden;
    max-width: 100%;
}

/* Keep Inter for UI text without overriding Streamlit's Material icon font */
.stMarkdown, .stText, .stCaption, .stAlert, .stSelectbox,
.stButton button, [data-testid="stChatInput"] textarea, [data-testid="stMetric"] {
    font-family: 'Inter', sans-serif;
}

/* Ensure sidebar toggle and other Material icons render as icons, never raw text */
[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined,
.material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    font-feature-settings: 'liga';
    -webkit-font-feature-settings: 'liga';
    font-variant-ligatures: normal;
}

/* ── App background & overflow guard ─────────────────────── */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    overflow-x: hidden;
    max-width: 100%;
}
.stApp {
    background: linear-gradient(135deg, #0F0F1A 0%, #16213E 60%, #0F0F1A 100%);
}
.block-container {
    max-width: 1200px;
    padding: 1.5rem 2rem 2.5rem;
    box-sizing: border-box;
}

/* ── Hero header ─────────────────────────────────────────── */
.hero-wrap {
    text-align: center;
    padding: 2rem 1rem 1.4rem;
    border-bottom: 1px solid rgba(124,58,237,0.25);
    margin-bottom: 1.25rem;
}
.hero-title {
    font-size: clamp(1.65rem, 4vw, 2.75rem);
    font-weight: 800;
    line-height: 1.15;
    background: linear-gradient(90deg, #A78BFA, #7C3AED, #EC4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.03em;
    margin: 0;
}
.hero-sub {
    color: #94A3B8;
    font-size: clamp(0.85rem, 1.8vw, 1.05rem);
    line-height: 1.5;
    margin-top: 6px;
    overflow-wrap: anywhere;
}
.hero-badge {
    display: inline-block;
    max-width: 100%;
    box-sizing: border-box;
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(124,58,237,0.4);
    color: #A78BFA;
    font-size: clamp(0.66rem, 1.2vw, 0.78rem);
    font-weight: 600;
    border-radius: 20px;
    padding: 4px 12px;
    margin-top: 10px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    white-space: normal;
    line-height: 1.35;
}

/* ── Sidebar ──────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #11112a !important;
    border-right: 1px solid rgba(124,58,237,0.2) !important;
}
.sidebar-logo {
    font-size: 1.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #A78BFA, #7C3AED);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 0.75rem 0 0.5rem;
    border-bottom: 1px solid rgba(124,58,237,0.2);
    margin-bottom: 1rem;
}
.stat-card {
    background: rgba(124,58,237,0.08);
    border: 1px solid rgba(124,58,237,0.2);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    overflow-wrap: anywhere;
}
.stat-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
}
.stat-value {
    font-size: 1.35rem;
    font-weight: 700;
    color: #A78BFA;
}
.stat-sub {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 2px;
}
.dot-green  { color: #34D399; }
.dot-orange { color: #FB923C; }
.dot-red    { color: #F87171; }

/* ── Tabs ─────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(124,58,237,0.15);
    max-width: 100%;
    box-sizing: border-box;
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    font-size: 0.9rem;
    font-weight: 600;
    color: #94A3B8;
    padding: 10px 20px;
    background: transparent;
    border: none;
    transition: all 0.2s;
    min-width: 0;
    white-space: normal;
    line-height: 1.25;
}
.stTabs [aria-selected="true"] {
    background: rgba(124,58,237,0.25) !important;
    color: #A78BFA !important;
    border: 1px solid rgba(124,58,237,0.4) !important;
}

/* ── Chat messages (native st.chat_message override) ─────── */
[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 4px;
    margin-bottom: 8px;
    animation: msgIn 0.25s ease-out;
    max-width: 100%;
    overflow-wrap: anywhere;
}
@keyframes msgIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0);   }
}

/* ── Source chunk card ───────────────────────────────────── */
.chunk-card {
    background: rgba(124,58,237,0.07);
    border: 1px solid rgba(124,58,237,0.2);
    border-left: 3px solid #7C3AED;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
    font-size: 0.9rem;
    color: #CBD5E1;
    line-height: 1.6;
    overflow-wrap: anywhere;
    word-break: break-word;
}
.chunk-meta {
    font-size: 0.75rem;
    color: #64748B;
    margin-bottom: 6px;
    overflow-wrap: anywhere;
}
.score-badge {
    display: inline-block;
    background: rgba(52,211,153,0.12);
    border: 1px solid rgba(52,211,153,0.3);
    color: #34D399;
    border-radius: 20px;
    padding: 1px 9px;
    font-size: 0.73rem;
    font-weight: 600;
    margin-left: 6px;
}

/* ── Upload area ──────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(124,58,237,0.35) !important;
    border-radius: 14px !important;
    padding: 10px !important;
    background: rgba(124,58,237,0.04) !important;
    transition: border-color 0.2s;
    max-width: 100%;
    box-sizing: border-box;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(124,58,237,0.6) !important;
}
[data-testid="stFileUploaderDropzone"] {
    flex-wrap: wrap !important;
    gap: 8px;
}

/* ── Progress bar ─────────────────────────────────────────── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #7C3AED, #EC4899) !important;
    border-radius: 8px;
}

/* ── Buttons ──────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #6D28D9) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 1.25rem !important;
    min-height: 44px !important;
    white-space: normal !important;
    line-height: 1.25 !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #6D28D9, #5B21B6) !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.45) !important;
    transform: translateY(-1px) !important;
}

/* ── Chat input ───────────────────────────────────────────── */
[data-testid="stChatInput"] textarea {
    background: #1A1A2E !important;
    border: 1px solid rgba(124,58,237,0.35) !important;
    border-radius: 12px !important;
    color: #E2E8F0 !important;
    font-size: 0.95rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #7C3AED !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important;
}

/* ── Selectbox ────────────────────────────────────────────── */
[data-baseweb="select"] {
    border-radius: 10px !important;
    max-width: 100%;
}

/* ── Info / Success / Error ───────────────────────────────── */
.stAlert {
    border-radius: 12px !important;
    border-left-width: 4px !important;
    overflow-wrap: anywhere;
    word-break: break-word;
}

/* ── Metrics ──────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: rgba(124,58,237,0.08);
    border: 1px solid rgba(124,58,237,0.2);
    border-radius: 12px;
    padding: 10px 12px;
}

/* ── Audio player & media ─────────────────────────────────── */
audio, img {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box;
}
audio {
    border-radius: 10px;
    background: #1A1A2E;
    margin-top: 6px;
    filter: hue-rotate(240deg) saturate(0.7);
}
pre, code {
    max-width: 100%;
    box-sizing: border-box;
    overflow-x: auto;
}

/* ── Indexed file card ────────────────────────────────────── */
.file-card {
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(124,58,237,0.18);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 8px;
    max-width: 100%;
    box-sizing: border-box;
}
.file-card > div:last-child {
    min-width: 0;
    flex: 1;
}
.file-icon { font-size: 1.4rem; flex-shrink: 0; }
.file-name {
    font-weight: 600;
    color: #E2E8F0;
    font-size: 0.94rem;
    overflow-wrap: anywhere;
    word-break: break-word;
}
.file-size {
    font-size: 0.78rem;
    color: #64748B;
    overflow-wrap: anywhere;
}

/* ── Welcome card ─────────────────────────────────────────── */
.welcome-card {
    text-align: center;
    padding: 2.5rem 1.5rem;
    border: 2px dashed rgba(124,58,237,0.3);
    border-radius: 18px;
    background: rgba(124,58,237,0.04);
    margin-top: 1rem;
    box-sizing: border-box;
}
.welcome-icon { font-size: 3rem; margin-bottom: 0.85rem; }
.welcome-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 0.5rem;
}
.welcome-desc {
    color: #94A3B8;
    font-size: 0.94rem;
    line-height: 1.6;
    overflow-wrap: anywhere;
}

/* ── Pipeline step row ────────────────────────────────────── */
.step-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 12px;
    border-radius: 8px;
    margin-bottom: 6px;
    font-size: 0.88rem;
    font-weight: 500;
    overflow-wrap: anywhere;
}
.step-done   { background: rgba(52,211,153,0.08); color: #34D399; border: 1px solid rgba(52,211,153,0.2); }
.step-active { background: rgba(124,58,237,0.1);  color: #A78BFA; border: 1px solid rgba(124,58,237,0.3); }
.step-wait   { background: rgba(255,255,255,0.03); color: #475569; border: 1px solid rgba(255,255,255,0.06); }

/* ── Responsive: Tablet (≤900px) ─────────────────────────── */
@media (max-width: 900px) {
    .block-container { padding: 1.25rem 1.25rem 2rem; }
    .hero-wrap { padding: 1.5rem 0.75rem 1.15rem; }
    .stTabs [data-baseweb="tab"] { padding: 9px 14px; font-size: 0.84rem; }
}

/* ── Responsive: Mobile (≤640px, down to 360px) ──────────── */
@media (max-width: 640px) {
    .block-container { padding: 0.9rem 0.75rem 2rem !important; }
    .hero-wrap { padding: 1.2rem 0.4rem 1rem; margin-bottom: 1rem; }
    .hero-badge { padding: 4px 10px; }

    /* Stack multi-column content cleanly on phones */
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.75rem !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 100% !important;
        flex: none !important;
    }

    /* Full-width balanced tabs on narrow screens */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 1 1 0%;
        justify-content: center;
        text-align: center;
        padding: 8px 6px;
        font-size: 0.8rem;
    }

    /* Comfortable touch targets */
    .stButton > button { font-size: 0.95rem !important; padding: 0.65rem 1rem !important; }
    [data-testid="stChatInput"] textarea { font-size: 1rem !important; }

    /* Compact cards */
    .stat-card { padding: 10px 12px; }
    .stat-value { font-size: 1.15rem; }
    .file-card { padding: 10px 12px; gap: 10px; }
    .file-icon { font-size: 1.2rem; }
    .welcome-card { padding: 1.75rem 1rem; }
    .welcome-icon { font-size: 2.4rem; }
    .welcome-title { font-size: 1.1rem; }
    .welcome-desc { font-size: 0.88rem; }
    .chunk-card { font-size: 0.84rem; padding: 10px 12px; }
    .score-badge { margin-left: 0; margin-top: 4px; }
    .sidebar-logo { font-size: 1.2rem; }
    [data-testid="stFileUploader"] { padding: 8px !important; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# AUTHENTICATION GATE  (blocks everything before login)
# ─────────────────────────────────────────────────────────────────────────────
def render_auth_gate():
    app_password = get_app_password()
    if app_password is not None and auth.is_authenticated(st.session_state):
        return

    st.markdown("""
    <style>
    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
    .block-container {
        max-width: 480px !important;
        padding: 4.5rem 1.25rem 2.5rem !important;
    }
    .login-brand {
        text-align: center;
        margin-bottom: 1.35rem;
    }
    .login-icon {
        font-size: 2.75rem;
        line-height: 1;
        margin-bottom: 0.5rem;
    }
    .login-title {
        font-size: clamp(1.65rem, 5vw, 2.2rem);
        font-weight: 800;
        line-height: 1.15;
        background: linear-gradient(90deg, #A78BFA, #7C3AED, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.03em;
        margin: 0;
    }
    .login-sub {
        color: #94A3B8;
        font-size: 0.92rem;
        line-height: 1.5;
        margin-top: 0.45rem;
        overflow-wrap: anywhere;
    }
    .login-card {
        background: rgba(17, 17, 42, 0.92);
        border: 1px solid rgba(124, 58, 237, 0.35);
        border-radius: 18px;
        padding: 1.5rem 1.4rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
        color: #CBD5E1;
        font-size: 0.92rem;
        line-height: 1.6;
        overflow-wrap: anywhere;
    }
    .login-card h3 {
        margin: 0 0 0.65rem;
        color: #E2E8F0;
        font-size: 1.1rem;
    }
    .login-card code {
        background: rgba(124, 58, 237, 0.16);
        color: #C4B5FD;
        border-radius: 6px;
        padding: 1px 6px;
        font-size: 0.86rem;
    }
    .login-card pre {
        background: #0F0F1A;
        border: 1px solid rgba(124, 58, 237, 0.25);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin: 0.6rem 0;
        color: #E2E8F0;
        overflow-x: auto;
    }
    .login-note {
        text-align: center;
        color: #64748B;
        font-size: 0.78rem;
        line-height: 1.45;
        margin-top: 1rem;
    }
    [data-testid="stForm"] {
        background: rgba(17, 17, 42, 0.92) !important;
        border: 1px solid rgba(124, 58, 237, 0.35) !important;
        border-radius: 18px !important;
        padding: 1.6rem 1.45rem 1.35rem !important;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45) !important;
    }
    [data-testid="stTextInput"] label {
        color: #CBD5E1 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }
    [data-testid="stTextInput"] input {
        background: #1A1A2E !important;
        border: 1px solid rgba(124, 58, 237, 0.35) !important;
        border-radius: 10px !important;
        color: #E2E8F0 !important;
        font-size: 1rem !important;
        min-height: 44px !important;
    }
    [data-testid="stTextInput"] input:focus {
        border-color: #7C3AED !important;
        box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.2) !important;
    }
    [data-testid="stFormSubmitButton"] > button {
        width: 100% !important;
        background: linear-gradient(90deg, #7C3AED, #6D28D9) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.98rem !important;
        min-height: 46px !important;
        margin-top: 0.35rem !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(90deg, #6D28D9, #5B21B6) !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.45) !important;
        transform: translateY(-1px) !important;
    }
    @media (max-width: 640px) {
        .block-container {
            max-width: 100% !important;
            padding: 2rem 0.9rem 2rem !important;
        }
        [data-testid="stForm"] {
            padding: 1.25rem 1.05rem 1.15rem !important;
            border-radius: 14px !important;
        }
        .login-card {
            padding: 1.25rem 1.05rem;
            border-radius: 14px;
        }
    }
    </style>
    <div class="login-brand">
        <div class="login-icon">🎬</div>
        <h1 class="login-title">VideoMind AI</h1>
        <div class="login-sub">Private RAG Workspace · Enter your access password to continue</div>
    </div>
    """, unsafe_allow_html=True)

    if app_password is None:
        st.session_state[auth.AUTH_STATE_KEY] = False
        st.markdown("""
        <div class="login-card">
            <h3>Setup Required</h3>
            <p>Access is blocked because <code>APP_PASSWORD</code> is not configured.</p>
            <p>Set it in Streamlit Secrets (<code>.streamlit/secrets.toml</code> or Streamlit Cloud):</p>
            <pre>APP_PASSWORD = "your-strong-password"</pre>
            <p>Or set it in your environment / local <code>.env</code> file:</p>
            <pre>APP_PASSWORD=your-strong-password</pre>
            <p style="margin-bottom:0; color:#94A3B8; font-size:0.84rem;">
                Restart or redeploy the app after adding the secret.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    remaining_lockout = auth.get_remaining_lockout_seconds(st.session_state)
    if remaining_lockout > 0:
        st.warning(
            f"Too many wrong attempts. Please wait {remaining_lockout} "
            f"second{'s' if remaining_lockout != 1 else ''} before trying again."
        )

    with st.form("login_form", clear_on_submit=True):
        entered_password = st.text_input(
            "Access Password",
            type="password",
            placeholder="Enter password",
            autocomplete="current-password",
        )
        submitted = st.form_submit_button("🔓  Sign In", use_container_width=True)

    if submitted:
        result = auth.attempt_login(st.session_state, entered_password, app_password)
        if result["ok"]:
            st.rerun()
        elif result["status"] == "rate_limited":
            st.warning(result["error"])
        else:
            st.error(result["error"])

    st.markdown(
        '<div class="login-note">Each browser session stays private and is isolated from other sessions.</div>',
        unsafe_allow_html=True,
    )
    st.stop()


render_auth_gate()

import torch
from gtts import gTTS


# ─────────────────────────────────────────────────────────────────────────────
# CACHED RESOURCE LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_core_resources():
    from sentence_transformers import SentenceTransformer
    from google import genai
    from google.genai import types
    from config import get_gemini_api_key
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    client = genai.Client(
        api_key=get_gemini_api_key(),
        http_options=types.HttpOptions(timeout=CHAT_TIMEOUT_SECONDS * 1000),
    )
    return embed_model, client, device


def load_faiss_data(vector_db_dir, expected_dimension):
    import faiss
    index_path = os.path.join(vector_db_dir, "faiss_index.bin")
    meta_path = os.path.join(vector_db_dir, "metadata.json")
    if os.path.exists(index_path) and os.path.exists(meta_path):
        try:
            idx = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if idx.d != expected_dimension:
                return None, None
            if idx.ntotal != len(meta):
                return None, None
            return idx, meta
        except Exception:
            pass
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE & PRIVATE STORAGE
# ─────────────────────────────────────────────────────────────────────────────
import pipeline

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []

session_id = st.session_state.session_id
session_dirs = pipeline.get_session_dirs(session_id)
CACHE_AUDIO_DIR = session_dirs["response_cache"]

now = time.time()
last_cleanup = st.session_state.get("last_cleanup_at", 0)
if now - last_cleanup >= SESSION_CLEANUP_INTERVAL_SECONDS:
    pipeline.cleanup_old_sessions(
        max_age_seconds=SESSION_TTL_SECONDS,
        active_session_id=session_id,
        now=now,
    )
    st.session_state.last_cleanup_at = now

local_whisper_available = is_local_whisper_available()

with st.spinner("Loading AI models…"):
    embed_model, gemini_client, torch_device = load_core_resources()

embedding_dimension = embed_model.get_embedding_dimension()
index, metadata = load_faiss_data(session_dirs["vector_db"], embedding_dimension)
if index is None and any(name.endswith(".json") for name in os.listdir(session_dirs["chunks"])):
    with st.spinner("Rebuilding your vector index for the current embedding model…"):
        pipeline.rebuild_embeddings_and_index(
            embed_model=embed_model,
            chunk_folder=session_dirs["chunks"],
            embeddings_folder=session_dirs["embeddings"],
            vector_db_folder=session_dirs["vector_db"],
        )
    index, metadata = load_faiss_data(session_dirs["vector_db"], embedding_dimension)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🎬 VideoMind AI</div>', unsafe_allow_html=True)

    # Status indicators
    gemini_model = get_gemini_model()
    api_dot   = '<span class="dot-green">●</span>'
    gpu_dot   = '<span class="dot-green">●</span>' if torch_device == "cuda" else '<span class="dot-orange">●</span>'
    gpu_label = "GPU · CUDA" if torch_device == "cuda" else "CPU · No GPU"

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">API Connection</div>
        <div style="font-size:0.9rem; color:#94A3B8;">{api_dot} {html.escape(gemini_model)} · Connected</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Compute Device</div>
        <div style="font-size:0.9rem; color:#94A3B8;">{gpu_dot} {gpu_label}</div>
    </div>
    """, unsafe_allow_html=True)

    # FAISS Stats (session-private)
    if index is not None:
        unique_vids = len(set(m["source_file"] for m in metadata))
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Your Vector Database</div>
            <div class="stat-value">{index.ntotal:,}</div>
            <div class="stat-sub">chunks · {unique_vids} file{"s" if unique_vids != 1 else ""} · dim {index.d}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Your Vector Database</div>
            <div style="font-size:0.85rem; color:#F87171;">● Not initialized — upload a video first</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🗑️  Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🧹  Delete My Session Data", use_container_width=True):
        pipeline.delete_session_data(session_dirs)
        auth.reset_private_session_state(st.session_state)
        st.rerun()

    if st.button("🔒  Log Out", use_container_width=True):
        auth.logout_session(
            st.session_state,
            delete_fn=pipeline.delete_session_data,
            session_dirs=session_dirs,
        )
        st.rerun()

    st.markdown(
        "<div style='text-align:center; font-size:0.74rem; color:#64748B; margin-top:8px;'>"
        "Uploads and transcripts are private to this browser session, cleared on logout, and auto-delete after 2 hours of inactivity."
        "</div>",
        unsafe_allow_html=True,
    )

    # Chat count info
    msg_count = len([m for m in st.session_state.messages if m["role"] == "user"])
    st.markdown(f"<div style='text-align:center; font-size:0.78rem; color:#475569; margin-top:10px;'>{msg_count} question{"s" if msg_count != 1 else ""} asked this session</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────
badge_text = (
    "Powered by Gemini · Whisper · FAISS · BGE-small"
    if local_whisper_available
    else "Powered by Gemini · FAISS · BGE-small"
)
st.markdown(f"""
<div class="hero-wrap">
    <div class="hero-title">🎬 VideoMind AI</div>
    <div class="hero-sub">Retrieval-Augmented Generation · Ask anything about your videos</div>
    <div class="hero-badge">{badge_text}</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_chat, tab_manager = st.tabs(["💬  Chat with Videos", "📁  Video Manager"])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ═════════════════════════════════════════════════════════════════════════════
with tab_chat:
    if index is None or metadata is None:
        st.markdown("""
        <div class="welcome-card">
            <div class="welcome-icon">🎥</div>
            <div class="welcome-title">No videos indexed yet</div>
            <div class="welcome-desc">
                Go to the <strong>📁 Video Manager</strong> tab, upload an MP4 file,<br>
                and click <strong>Process & Index Video</strong>.<br><br>
                Once your video is indexed, come back here and start chatting!
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Render chat history ──────────────────────────────────────────────
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"],
                                 avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])

                if msg["role"] == "assistant":
                    col_audio, col_blank = st.columns([3, 1])
                    with col_audio:
                        if msg.get("audio_path") and os.path.exists(msg["audio_path"]):
                            st.audio(msg["audio_path"], format="audio/mp3")

                    if msg.get("sources"):
                        with st.expander(f"📚 View {len(msg['sources'])} retrieved source segments"):
                            for i, src in enumerate(msg["sources"]):
                                safe_file = html.escape(str(src["file"]))
                                safe_text = html.escape(str(src["text"]))
                                st.markdown(f"""
                                <div class="chunk-card">
                                    <div class="chunk-meta">
                                        📄 <strong>{safe_file}</strong> &nbsp;·&nbsp; Chunk #{src.get('chunk_id', i+1)}
                                        <span class="score-badge">score {src['score']:.3f}</span>
                                    </div>
                                    {safe_text}
                                </div>
                                """, unsafe_allow_html=True)

        # ── Chat input ───────────────────────────────────────────────────────
        question = st.chat_input("Ask a question about the indexed videos…")
        if question:
            # Show user message immediately
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(question)

            # Embed + search
            q_emb = embed_model.encode([question], normalize_embeddings=True)
            scores, idxs = index.search(q_emb, 5)

            context_str   = ""
            retrieved_sources = []
            for rank, idx_val in enumerate(idxs[0]):
                if idx_val == -1:
                    continue
                item = metadata[idx_val]
                retrieved_sources.append({
                    "file":     item["source_file"],
                    "chunk_id": item["chunk_id"],
                    "score":    float(scores[0][rank]),
                    "text":     item["text"],
                })
                context_str += (
                    f"Source: {item['source_file']} | Chunk: {item['chunk_id']}\n"
                    f"{item['text']}\n\n{'─'*50}\n"
                )

            prompt = f"""You are a helpful AI assistant.
Answer ONLY using the context provided below.
If the answer cannot be found, reply exactly: "I couldn't find this information in the uploaded videos."

Context:
{context_str}

Question: {question}
Answer:"""

            with st.chat_message("assistant", avatar="🤖"):
                chat_error = None
                response_text = None
                with st.spinner("Thinking…"):
                    try:
                        resp = pipeline.generate_content_with_timeout(
                            gemini_client,
                            model=gemini_model,
                            contents=prompt,
                            timeout_seconds=CHAT_TIMEOUT_SECONDS,
                        )
                        if not resp or not getattr(resp, "text", None):
                            raise RuntimeError("Gemini returned an empty response.")
                        response_text = resp.text.strip()
                    except Exception as exc:
                        pipeline._log_gemini_exception("chat", exc)
                        chat_error = pipeline.format_friendly_gemini_error(exc)

                audio_filepath = None
                if chat_error:
                    response_text = f"⚠️ {chat_error}"
                    st.error(chat_error)
                else:
                    st.markdown(response_text)

                    # Generate TTS
                    audio_fname    = f"response_{uuid.uuid4().hex[:8]}.mp3"
                    audio_filepath = os.path.join(CACHE_AUDIO_DIR, audio_fname)
                    try:
                        tts = gTTS(text=response_text, lang="en")
                        tts.save(audio_filepath)
                        col_audio, _ = st.columns([3, 1])
                        with col_audio:
                            st.audio(audio_filepath, format="audio/mp3")
                    except Exception as e:
                        st.warning(f"Audio generation failed: {pipeline._redact_sensitive_text(str(e))}")
                        audio_filepath = None

                if retrieved_sources:
                    with st.expander(f"📚 View {len(retrieved_sources)} retrieved source segments"):
                        for i, src in enumerate(retrieved_sources):
                            safe_file = html.escape(str(src["file"]))
                            safe_text = html.escape(str(src["text"]))
                            st.markdown(f"""
                            <div class="chunk-card">
                                <div class="chunk-meta">
                                    📄 <strong>{safe_file}</strong> &nbsp;·&nbsp; Chunk #{src.get('chunk_id', i+1)}
                                    <span class="score-badge">score {src['score']:.3f}</span>
                                </div>
                                {safe_text}
                            </div>
                            """, unsafe_allow_html=True)

            # Save to session state
            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.messages.append({
                "role":       "assistant",
                "content":    response_text,
                "audio_path": audio_filepath,
                "sources":    retrieved_sources,
            })


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — VIDEO MANAGER
# ═════════════════════════════════════════════════════════════════════════════
with tab_manager:
    col_left, col_right = st.columns([1.1, 0.9], gap="large")

    # ── LEFT: Upload & Process ───────────────────────────────────────────────
    with col_left:
        st.markdown("### 📤 Upload & Index a New Video")

        engine_map = {
            "⚡ Gemini Flash (Instant Cloud AI • ~3s • 0% CPU)": "gemini",
        }
        if local_whisper_available:
            engine_map.update({
                "Whisper tiny (Fast local)": "tiny",
                "Whisper base (Balanced local)": "base",
                "Whisper small (Local)": "small",
                "Whisper medium (Local)": "medium",
            })

        transcribe_model_label = st.selectbox(
            "Transcription Engine",
            options=list(engine_map),
            index=0,
            help="Gemini Flash transcribes instantly via Google Cloud with 0% CPU load, avoiding server throttling.",
        )
        selected_engine = engine_map.get(transcribe_model_label, "gemini")

        uploaded_file = st.file_uploader(
            f"Drop your video or audio file here  •  Max {MAX_UPLOAD_SIZE_MB} MB  •  MP4, MOV, AVI, MKV, MP3, WAV, M4A, AAC",
            type=["mp4", "mov", "avi", "mkv", "mp3", "wav", "m4a", "aac", "ogg"],
            label_visibility="visible",
        )

        if uploaded_file is not None:
            # Show file info
            file_mb = uploaded_file.size / (1024 * 1024)
            safe_upload_name = pipeline.sanitize_filename(uploaded_file.name)
            oversized = uploaded_file.size > MAX_UPLOAD_SIZE_BYTES
            status_note = f"{file_mb:.1f} MB · exceeds {MAX_UPLOAD_SIZE_MB} MB limit" if oversized else f"{file_mb:.1f} MB · ready to process"
            st.markdown(f"""
            <div class="file-card" style="margin-top:12px;">
                <div class="file-icon">🎬</div>
                <div>
                    <div class="file-name">{html.escape(safe_upload_name)}</div>
                    <div class="file-size">{status_note}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if oversized:
                st.error(
                    f"This file is {file_mb:.1f} MB. Please upload a video or audio file "
                    f"that is {MAX_UPLOAD_SIZE_MB} MB or smaller."
                )
            elif st.button("🚀  Process & Index Video", use_container_width=True):
                video_save_path = os.path.join(session_dirs["videos"], safe_upload_name)
                with open(video_save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                base = os.path.splitext(safe_upload_name)[0]
                audio_out    = os.path.join(session_dirs["audios"],      f"{base}.mp3")
                trans_json   = os.path.join(session_dirs["transcripts"], f"{base}.json")
                text_out     = os.path.join(session_dirs["texts"],       f"{base}.txt")
                chunks_out   = os.path.join(session_dirs["chunks"],      f"{base}_chunks.json")

                # ── Pipeline Steps UI ────────────────────────────────────────
                steps = [
                    ("🎵", "Extracting Audio",       "audio"),
                    ("📝", "Transcribing Speech",    "transcribe"),
                    ("✂️",  "Chunking Text",          "chunk"),
                    ("🔢", "Generating Embeddings",  "embed"),
                    ("🗂️",  "Updating FAISS Index",   "index"),
                ]

                step_placeholder = st.empty()
                progress_bar     = st.progress(0)
                status_box       = st.empty()

                def render_steps(active_i, done_set):
                    html_steps = ""
                    for si, (icon, label, key) in enumerate(steps):
                        if key in done_set:
                            cls = "step-done";   symbol = "✓"
                        elif si == active_i:
                            cls = "step-active"; symbol = "⟳"
                        else:
                            cls = "step-wait";   symbol = "○"
                        html_steps += f'<div class="step-row {cls}">{symbol} {icon} {label}</div>'
                    step_placeholder.markdown(html_steps, unsafe_allow_html=True)

                done = set()
                try:
                    # Step 1: Audio
                    render_steps(0, done)
                    status_box.info("⏳ Extracting audio from video…")
                    pipeline.extract_audio(video_save_path, audio_out)
                    done.add("audio"); progress_bar.progress(20)

                    # Step 2: Transcribe
                    render_steps(1, done)
                    status_box.info("⏳ Transcribing audio…")
                    pipeline.transcribe_audio(
                        audio_out,
                        trans_json,
                        text_out,
                        selected_engine,
                        allow_local_fallback=local_whisper_available,
                    )
                    done.add("transcribe"); progress_bar.progress(50)

                    # Step 3: Chunk
                    render_steps(2, done)
                    status_box.info("⏳ Splitting transcript into chunks…")
                    pipeline.chunk_text(text_out, chunks_out)
                    done.add("chunk"); progress_bar.progress(65)

                    # Step 4 + 5: Embed & Index (session-private)
                    render_steps(3, done)
                    status_box.info("⏳ Computing embeddings & rebuilding your FAISS index…")
                    pipeline.rebuild_embeddings_and_index(
                        embed_model=embed_model,
                        chunk_folder=session_dirs["chunks"],
                        embeddings_folder=session_dirs["embeddings"],
                        vector_db_folder=session_dirs["vector_db"],
                    )
                    pipeline.touch_session(session_dirs["root"])
                    done.add("embed"); done.add("index"); progress_bar.progress(100)

                    render_steps(5, done)
                    status_box.success(f"✅ **'{safe_upload_name}'** indexed successfully!")

                    time.sleep(1.0)
                    st.rerun()

                except Exception as e:
                    friendly = pipeline.format_friendly_gemini_error(e)
                    status_box.error(f"❌ {friendly}")

    # ── RIGHT: Indexed Files ─────────────────────────────────────────────────
    with col_right:
        st.markdown("### 📚 Indexed Video Files")

        texts_dir = session_dirs["texts"]
        indexed = sorted([f for f in os.listdir(texts_dir) if f.endswith(".txt")]) if os.path.exists(texts_dir) else []
        video_files = os.listdir(session_dirs["videos"]) if os.path.exists(session_dirs["videos"]) else []
        display_by_stem = {os.path.splitext(v)[0]: v for v in video_files}

        if indexed:
            for fname in indexed:
                fpath = os.path.join(texts_dir, fname)
                kb    = os.path.getsize(fpath) / 1024
                stem = os.path.splitext(fname)[0]
                display_name = display_by_stem.get(stem, stem)
                # Count chunks for this file
                chunk_file = os.path.join(session_dirs["chunks"], f"{stem}_chunks.json")
                n_chunks = 0
                if os.path.exists(chunk_file):
                    with open(chunk_file, "r", encoding="utf-8") as cf:
                        n_chunks = len(json.load(cf))

                st.markdown(f"""
                <div class="file-card">
                    <div class="file-icon">🎬</div>
                    <div>
                        <div class="file-name">{html.escape(display_name)}</div>
                        <div class="file-size">{kb:.1f} KB transcript · {n_chunks} chunks indexed</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align:center; padding:2rem; color:#475569; font-size:0.9rem;">
                No videos indexed in this session yet.<br>Upload a file on the left to get started.
            </div>
            """, unsafe_allow_html=True)

        # ── Total stats summary ──────────────────────────────────────────────
        if index is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Videos", len(indexed))
            with c2:
                st.metric("Chunks", f"{index.ntotal:,}")
            with c3:
                st.metric("Dim", index.d)
