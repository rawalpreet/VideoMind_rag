import os
import time
import uuid
import json
import streamlit as st
import torch
from gtts import gTTS

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VideoMind AI – RAG Agent",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CACHE_AUDIO_DIR = os.path.join("audios", "response_cache")
REQUIRED_DIRS = ["videos", "audios", "transcripts", "texts", "chunks", "embeddings", "vector_db", CACHE_AUDIO_DIR]
for d in REQUIRED_DIRS:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"], [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

/* ── App background ──────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0F0F1A 0%, #16213E 60%, #0F0F1A 100%);
}

/* ── Hero header ─────────────────────────────────────────── */
.hero-wrap {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid rgba(124,58,237,0.25);
    margin-bottom: 1.5rem;
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #A78BFA, #7C3AED, #EC4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    margin: 0;
}
.hero-sub {
    color: #94A3B8;
    font-size: 1.05rem;
    margin-top: 6px;
}
.hero-badge {
    display: inline-block;
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(124,58,237,0.4);
    color: #A78BFA;
    font-size: 0.78rem;
    font-weight: 600;
    border-radius: 20px;
    padding: 3px 12px;
    margin-top: 10px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Sidebar ──────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #11112a !important;
    border-right: 1px solid rgba(124,58,237,0.2) !important;
}
.sidebar-logo {
    font-size: 1.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #A78BFA, #7C3AED);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 1rem 0 0.5rem;
    border-bottom: 1px solid rgba(124,58,237,0.2);
    margin-bottom: 1rem;
}
.stat-card {
    background: rgba(124,58,237,0.08);
    border: 1px solid rgba(124,58,237,0.2);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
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
    gap: 4px;
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(124,58,237,0.15);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    font-size: 0.9rem;
    font-weight: 600;
    color: #94A3B8;
    padding: 10px 24px;
    background: transparent;
    border: none;
    transition: all 0.2s;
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
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 0.9rem;
    color: #CBD5E1;
    line-height: 1.6;
}
.chunk-meta {
    font-size: 0.75rem;
    color: #64748B;
    margin-bottom: 6px;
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
    margin-left: 8px;
}

/* ── Upload area ──────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(124,58,237,0.35) !important;
    border-radius: 14px !important;
    padding: 10px !important;
    background: rgba(124,58,237,0.04) !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(124,58,237,0.6) !important;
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
    padding: 0.55rem 1.5rem !important;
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
}

/* ── Info / Success / Error ───────────────────────────────── */
.stAlert {
    border-radius: 12px !important;
    border-left-width: 4px !important;
}

/* ── Audio player ─────────────────────────────────────────── */
audio {
    width: 100%;
    border-radius: 10px;
    background: #1A1A2E;
    margin-top: 6px;
    filter: hue-rotate(240deg) saturate(0.7);
}

/* ── Indexed file card ────────────────────────────────────── */
.file-card {
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(124,58,237,0.18);
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.file-icon { font-size: 1.5rem; }
.file-name { font-weight: 600; color: #E2E8F0; font-size: 0.95rem; }
.file-size { font-size: 0.78rem; color: #64748B; }

/* ── Welcome card ─────────────────────────────────────────── */
.welcome-card {
    text-align: center;
    padding: 3rem 2rem;
    border: 2px dashed rgba(124,58,237,0.3);
    border-radius: 18px;
    background: rgba(124,58,237,0.04);
    margin-top: 1rem;
}
.welcome-icon { font-size: 3.5rem; margin-bottom: 1rem; }
.welcome-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 0.5rem;
}
.welcome-desc { color: #64748B; font-size: 0.95rem; line-height: 1.6; }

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
}
.step-done   { background: rgba(52,211,153,0.08); color: #34D399; border: 1px solid rgba(52,211,153,0.2); }
.step-active { background: rgba(124,58,237,0.1);  color: #A78BFA; border: 1px solid rgba(124,58,237,0.3); }
.step-wait   { background: rgba(255,255,255,0.03); color: #475569; border: 1px solid rgba(255,255,255,0.06); }

/* ── Responsive: Tablet (≤900px) ─────────────────────────── */
@media (max-width: 900px) {
    .hero-title { font-size: 2rem; }
    .hero-sub   { font-size: 0.92rem; }
    .stTabs [data-baseweb="tab"] { padding: 8px 14px; font-size: 0.82rem; }
}

/* ── Responsive: Mobile (≤600px) ─────────────────────────── */
@media (max-width: 600px) {
    .hero-title { font-size: 1.5rem; letter-spacing: -0.5px; }
    .hero-sub   { font-size: 0.82rem; }
    .hero-wrap  { padding: 1.5rem 0.5rem 1rem; }
    .hero-badge { font-size: 0.68rem; padding: 2px 8px; }

    /* Stack the Video Manager columns vertically */
    [data-testid="stHorizontalBlock"] { flex-direction: column !important; }
    [data-testid="stHorizontalBlock"] > * { width: 100% !important; min-width: 100% !important; flex: none !important; }

    /* Bigger tap targets for buttons */
    .stButton > button { font-size: 1rem !important; padding: 0.7rem 1rem !important; }

    /* Larger chat input on mobile */
    [data-testid="stChatInput"] textarea { font-size: 1rem !important; }

    /* Tabs full-width on mobile */
    .stTabs [data-baseweb="tab"] { padding: 8px 10px; font-size: 0.78rem; }

    /* Stat cards compact */
    .stat-card { padding: 10px 12px; }
    .stat-value { font-size: 1.1rem; }

    /* File card compact */
    .file-card { padding: 10px 12px; gap: 8px; }
    .file-icon { font-size: 1.2rem; }

    /* Welcome card */
    .welcome-card { padding: 2rem 1rem; }
    .welcome-icon { font-size: 2.5rem; }
    .welcome-title { font-size: 1.1rem; }

    /* Chunk cards */
    .chunk-card { font-size: 0.82rem; padding: 10px 12px; }

    /* Sidebar always overlays on mobile (Streamlit default), shrink logo */
    .sidebar-logo { font-size: 1.2rem; }
}

/* ── Ensure images and audio stretch full-width ──────────── */
audio { width: 100% !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED RESOURCE LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_core_resources():
    from sentence_transformers import SentenceTransformer
    from google import genai
    from config import get_gemini_api_key
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    client = genai.Client(api_key=get_gemini_api_key())
    return embed_model, client, device


def load_faiss_data(expected_dimension):
    import faiss
    INDEX_PATH  = "vector_db/faiss_index.bin"
    META_PATH   = "vector_db/metadata.json"
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        try:
            idx = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if idx.d != expected_dimension:
                return None, None
            if idx.ntotal != len(meta):
                return None, None
            return idx, meta
        except Exception:
            pass
    return None, None


with st.spinner("Loading AI models…"):
    embed_model, gemini_client, torch_device = load_core_resources()

embedding_dimension = embed_model.get_embedding_dimension()
index, metadata = load_faiss_data(embedding_dimension)
if index is None and any(name.endswith(".json") for name in os.listdir("chunks")):
    import pipeline

    with st.spinner("Rebuilding the vector index for the current embedding model…"):
        pipeline.rebuild_embeddings_and_index(embed_model=embed_model)
    index, metadata = load_faiss_data(embedding_dimension)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🎬 VideoMind AI</div>', unsafe_allow_html=True)

    # Status indicators
    api_dot   = '<span class="dot-green">●</span>'
    gpu_dot   = '<span class="dot-green">●</span>' if torch_device == "cuda" else '<span class="dot-orange">●</span>'
    gpu_label = f"GPU · CUDA" if torch_device == "cuda" else "CPU · No GPU"

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">API Connection</div>
        <div style="font-size:0.9rem; color:#94A3B8;">{api_dot} Gemini Flash · Connected</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Compute Device</div>
        <div style="font-size:0.9rem; color:#94A3B8;">{gpu_dot} {gpu_label}</div>
    </div>
    """, unsafe_allow_html=True)

    # FAISS Stats
    if index is not None:
        unique_vids = len(set(m["source_file"] for m in metadata))
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Vector Database</div>
            <div class="stat-value">{index.ntotal:,}</div>
            <div class="stat-sub">chunks · {unique_vids} video{"s" if unique_vids != 1 else ""} · dim {index.d}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Vector Database</div>
            <div style="font-size:0.85rem; color:#F87171;">● Not initialized — upload a video first</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🗑️  Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Chat count info
    msg_count = len([m for m in st.session_state.messages if m["role"] == "user"])
    st.markdown(f"<div style='text-align:center; font-size:0.78rem; color:#475569; margin-top:10px;'>{msg_count} question{"s" if msg_count != 1 else ""} asked this session</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="hero-title">🎬 VideoMind AI</div>
    <div class="hero-sub">Retrieval-Augmented Generation · Ask anything about your videos</div>
    <div class="hero-badge">Powered by Gemini · Whisper · FAISS · BGE-small</div>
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
                                st.markdown(f"""
                                <div class="chunk-card">
                                    <div class="chunk-meta">
                                        📄 <strong>{src['file']}</strong> &nbsp;·&nbsp; Chunk #{src.get('chunk_id', i+1)}
                                        <span class="score-badge">score {src['score']:.3f}</span>
                                    </div>
                                    {src['text']}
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
                with st.spinner("Thinking…"):
                    response_text = "I couldn't find this information in the uploaded videos."
                    try:
                        resp = gemini_client.models.generate_content(
                            model="gemini-3.5-flash",
                            contents=prompt
                        )
                        response_text = resp.text.strip()
                    except Exception:
                        st.error("Gemini request failed. Check the API configuration and try again.")

                st.markdown(response_text)

                # Generate TTS
                audio_filepath = None
                audio_fname    = f"response_{uuid.uuid4().hex[:8]}.mp3"
                audio_filepath = os.path.join(CACHE_AUDIO_DIR, audio_fname)
                try:
                    tts = gTTS(text=response_text, lang="en")
                    tts.save(audio_filepath)
                    col_audio, _ = st.columns([3, 1])
                    with col_audio:
                        st.audio(audio_filepath, format="audio/mp3")
                except Exception as e:
                    st.warning(f"Audio generation failed: {e}")
                    audio_filepath = None

                if retrieved_sources:
                    with st.expander(f"📚 View {len(retrieved_sources)} retrieved source segments"):
                        for i, src in enumerate(retrieved_sources):
                            st.markdown(f"""
                            <div class="chunk-card">
                                <div class="chunk-meta">
                                    📄 <strong>{src['file']}</strong> &nbsp;·&nbsp; Chunk #{src.get('chunk_id', i+1)}
                                    <span class="score-badge">score {src['score']:.3f}</span>
                                </div>
                                {src['text']}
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

        from config import is_local_whisper_available

        local_whisper_available = is_local_whisper_available()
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
            "Drop your video or audio file here  •  MP4, MOV, AVI, MKV, MP3, WAV, M4A, AAC",
            type=["mp4", "mov", "avi", "mkv", "mp3", "wav", "m4a", "aac", "ogg"],
            label_visibility="visible",
        )

        if uploaded_file is not None:
            # Show file info
            file_mb = uploaded_file.size / (1024 * 1024)
            st.markdown(f"""
            <div class="file-card" style="margin-top:12px;">
                <div class="file-icon">🎬</div>
                <div>
                    <div class="file-name">{uploaded_file.name}</div>
                    <div class="file-size">{file_mb:.1f} MB · ready to process</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("🚀  Process & Index Video", use_container_width=True):
                video_save_path = os.path.join("videos", uploaded_file.name)
                with open(video_save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                base = os.path.splitext(uploaded_file.name)[0]
                audio_out    = os.path.join("audios",     f"{base}.mp3")
                trans_json   = os.path.join("transcripts", f"{base}.json")
                text_out     = os.path.join("texts",       f"{base}.txt")
                chunks_out   = os.path.join("chunks",      f"{base}_chunks.json")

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
                    html = ""
                    for si, (icon, label, key) in enumerate(steps):
                        if key in done_set:
                            cls = "step-done";   symbol = "✓"
                        elif si == active_i:
                            cls = "step-active"; symbol = "⟳"
                        else:
                            cls = "step-wait";   symbol = "○"
                        html += f'<div class="step-row {cls}">{symbol} {icon} {label}</div>'
                    step_placeholder.markdown(html, unsafe_allow_html=True)

                import pipeline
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

                    # Step 4 + 5: Embed & Index
                    render_steps(3, done)
                    status_box.info("⏳ Computing embeddings & rebuilding FAISS index…")
                    pipeline.rebuild_embeddings_and_index(embed_model=embed_model)
                    done.add("embed"); done.add("index"); progress_bar.progress(100)

                    render_steps(5, done)
                    status_box.success(f"✅ **'{uploaded_file.name}'** indexed successfully!")

                    # Reload
                    st.cache_resource.clear()
                    time.sleep(1.5)
                    st.rerun()

                except Exception as e:
                    status_code = getattr(e, "status_code", None)
                    status_text = f", status {status_code}" if status_code is not None else ""
                    error_type = getattr(e, "exception_type", type(e).__name__)
                    safe_message = getattr(e, "safe_message", None)
                    if safe_message is None:
                        safe_message = pipeline._redact_sensitive_text(str(e))
                    status_box.error(
                        f"❌ Pipeline error ({error_type}{status_text}): {safe_message}"
                    )

    # ── RIGHT: Indexed Files ─────────────────────────────────────────────────
    with col_right:
        st.markdown("### 📚 Indexed Video Files")

        TEXTS_DIR = "texts"
        indexed = sorted([f for f in os.listdir(TEXTS_DIR) if f.endswith(".txt")]) if os.path.exists(TEXTS_DIR) else []

        if indexed:
            for fname in indexed:
                fpath = os.path.join(TEXTS_DIR, fname)
                kb    = os.path.getsize(fpath) / 1024
                # Count chunks for this file
                chunk_file = os.path.join("chunks", fname.replace(".txt", "_chunks.json"))
                n_chunks = 0
                if os.path.exists(chunk_file):
                    with open(chunk_file, "r", encoding="utf-8") as cf:
                        n_chunks = len(json.load(cf))

                st.markdown(f"""
                <div class="file-card">
                    <div class="file-icon">🎬</div>
                    <div>
                        <div class="file-name">{fname.replace('.txt', '.mp4')}</div>
                        <div class="file-size">{kb:.1f} KB transcript · {n_chunks} chunks indexed</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align:center; padding:2rem; color:#475569; font-size:0.9rem;">
                No videos indexed yet.<br>Upload a video on the left to get started.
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
