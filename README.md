# 🎬 VideoMind AI — RAG Agent

> Ask anything about your videos using AI.

VideoMind AI is a **Retrieval-Augmented Generation (RAG)** application built with Streamlit. Upload any video, and it will transcribe, index, and let you chat with its content using Google Gemini.

---

## ✨ Features

- 🎬 **Video Upload** — MP4, MOV, AVI, MKV support
- 🎵 **Audio Extraction** — FFmpeg-powered
- 📝 **Speech Transcription** — OpenAI Whisper (tiny → medium)
- ✂️ **Semantic Chunking** — LangChain text splitters
- 🔢 **Vector Embeddings** — BGE-M3 via sentence-transformers
- 🗂️ **FAISS Vector Search** — Fast similarity retrieval
- 🤖 **AI Answers** — Google Gemini Flash
- 🔊 **Text-to-Speech** — gTTS audio playback

---

## 🚀 Deploy on Streamlit Community Cloud

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set your secret in **Advanced Settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
5. Click **Deploy**!

---

## 🛠️ Local Development

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key to .streamlit/secrets.toml
# (create the file — it's already gitignored)
echo 'GEMINI_API_KEY = "your-key-here"' > .streamlit/secrets.toml

# 5. Run the app
streamlit run app.py
```

> **Prerequisites**: Python 3.9+, FFmpeg installed and on PATH

---

## 🏗️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| Transcription | OpenAI Whisper |
| Embeddings | BAAI/BGE-M3 |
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
├── config.py           # Configuration (reads from secrets)
├── requirements.txt    # Python dependencies
├── packages.txt        # System packages (FFmpeg for Streamlit Cloud)
├── .streamlit/
│   └── config.toml     # Streamlit theme & settings
└── .gitignore
```
