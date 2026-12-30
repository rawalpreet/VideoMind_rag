# 🎬 VideoMind AI — RAG Agent

> Ask anything about your videos using AI.

VideoMind AI is a **Retrieval-Augmented Generation (RAG)** application built with Streamlit. Upload any video, and it will transcribe, index, and let you chat with its content using Google Gemini.

---

## ✨ Features

- 🎬 **Video Upload** — MP4, MOV, AVI, MKV support
- 🎵 **Audio Extraction** — FFmpeg-powered
- 📝 **Speech Transcription** — Gemini Flash on deployment; optional local OpenAI Whisper (tiny → medium)
- ✂️ **Semantic Chunking** — LangChain text splitters
- 🔢 **Vector Embeddings** — BAAI/bge-small-en-v1.5 via sentence-transformers
- 🗂️ **FAISS Vector Search** — Fast similarity retrieval
- 🤖 **AI Answers** — Google Gemini Flash
- 🔊 **Text-to-Speech** — gTTS audio playback

---

## 🚀 Deploy on Streamlit Community Cloud

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Choose **Python 3.12** in Advanced Settings and set these values in **Secrets**:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ENABLE_LOCAL_WHISPER = false
   ```
   The deployed app uses Gemini-only transcription. Local Whisper is not installed in the cloud environment.
5. Click **Deploy**!

---

## 🛠️ Local Development

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

# 2. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell

# 3. Install app dependencies plus local Whisper
python -m pip install -r requirements-local.txt

# 4. Copy .env.example to .env and set GEMINI_API_KEY there.
#    .env is gitignored; do not commit it.

# 5. Run the app
streamlit run app.py
```

`ENABLE_LOCAL_WHISPER` defaults to `false`. Gemini is used unless this setting is explicitly `true` and Whisper is installed; only then are local Whisper options and fallback enabled. To enable local Whisper, install `requirements-local.txt` and set `ENABLE_LOCAL_WHISPER=true`. On Windows, `imageio-ffmpeg` supplies FFmpeg if it is not installed separately.

---

## 🏗️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| Transcription | Gemini Flash (cloud), OpenAI Whisper (local) |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector Store | FAISS |
| LLM | Google Gemini Flash |
| TTS | gTTS |
| Audio Extract | FFmpeg |

---

## 📁 Project Structure

```
Rag_Project/
├── app.py              # Main Streamlit application
├── pipeline.py         # Video processing pipeline
├── config.py           # Gemini credentials and deployment flags
├── requirements.txt    # Python dependencies
├── requirements-local.txt  # Local Whisper and test dependencies
├── .env.example        # Local environment variable template
├── packages.txt        # System packages (FFmpeg for Streamlit Cloud)
└── .gitignore
```
