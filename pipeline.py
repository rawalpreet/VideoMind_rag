from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
import os
import re
import shutil
import subprocess
import json
import time
import traceback
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHAT_TIMEOUT_SECONDS, SESSION_TTL_SECONDS, is_local_whisper_available

logger = logging.getLogger(__name__)

# Configuration
SESSIONS_ROOT = "sessions"
VIDEO_FOLDER = "videos"
AUDIO_FOLDER = "audios"
TRANSCRIPT_FOLDER = "transcripts"
TEXT_FOLDER = "texts"
CHUNK_FOLDER = "chunks"
EMBEDDINGS_FOLDER = "embeddings"
VECTOR_DB_FOLDER = "vector_db"
SESSION_HEARTBEAT_FILE = ".last_active"

# Ensure all folders exist
for folder in [VIDEO_FOLDER, AUDIO_FOLDER, TRANSCRIPT_FOLDER, TEXT_FOLDER, CHUNK_FOLDER, EMBEDDINGS_FOLDER, VECTOR_DB_FOLDER]:
    os.makedirs(folder, exist_ok=True)

def get_ffmpeg_executable():
    """Get ffmpeg path, with automatic fallback to imageio_ffmpeg if system ffmpeg is missing."""
    ffmpeg_sys = shutil.which("ffmpeg")
    if ffmpeg_sys:
        return ffmpeg_sys

    try:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        bin_dir = os.path.dirname(ffmpeg_bin)
        
        # Create standard named binary if needed so whisper can find it in PATH
        alias_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        ffmpeg_alias = os.path.join(bin_dir, alias_name)
        if not os.path.exists(ffmpeg_alias):
            try:
                os.symlink(ffmpeg_bin, ffmpeg_alias)
            except Exception:
                try:
                    shutil.copyfile(ffmpeg_bin, ffmpeg_alias)
                    os.chmod(ffmpeg_alias, 0o755)
                except Exception:
                    pass

        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

        return ffmpeg_alias if os.path.exists(ffmpeg_alias) else ffmpeg_bin
    except Exception:
        return "ffmpeg"

def extract_audio(video_path, audio_path, status_callback=None):
    """Extract audio from video or convert audio format using FFmpeg."""
    if os.path.abspath(video_path) == os.path.abspath(audio_path):
        if status_callback:
            status_callback("Audio file ready.")
        return

    ext = os.path.splitext(video_path)[1].lower()
    if ext == ".mp3":
        shutil.copy2(video_path, audio_path)
        if status_callback:
            status_callback("Audio prepared.")
        return

    if status_callback:
        status_callback("Extracting/converting audio...")
    
    ffmpeg_cmd = get_ffmpeg_executable()
    cmd = [
        ffmpeg_cmd,
        "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "libmp3lame",
        "-q:a", "2",
        audio_path
    ]
    
    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        check=True
    )
    if status_callback:
        status_callback("Audio extraction completed.")

def sanitize_session_id(session_id):
    """Validate a session ID so it cannot traverse outside the sessions root."""
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", session_id):
        raise ValueError("Invalid session identifier.")
    return session_id


def sanitize_filename(filename):
    """Strip directory paths and unsafe characters from an uploaded filename."""
    raw_name = os.path.basename(str(filename or "")).strip()
    stem, ext = os.path.splitext(raw_name)
    safe_stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" ._")
    safe_ext = re.sub(r"[^A-Za-z0-9.]+", "", ext).lower()
    if not safe_stem:
        safe_stem = "upload"
    if len(safe_stem) > 100:
        safe_stem = safe_stem[:100].rstrip(" ._")
    return f"{safe_stem}{safe_ext}"


def touch_session(session_root):
    """Record the current time so idle session cleanup preserves active users."""
    os.makedirs(session_root, exist_ok=True)
    heartbeat_path = os.path.join(session_root, SESSION_HEARTBEAT_FILE)
    with open(heartbeat_path, "w", encoding="utf-8") as f:
        f.write(str(time.time()))


def get_session_dirs(session_id, base_dir=SESSIONS_ROOT):
    """Return and create isolated storage directories for a single browser session."""
    safe_id = sanitize_session_id(session_id)
    root = os.path.join(base_dir, safe_id)
    dirs = {
        "root": root,
        "videos": os.path.join(root, "videos"),
        "audios": os.path.join(root, "audios"),
        "transcripts": os.path.join(root, "transcripts"),
        "texts": os.path.join(root, "texts"),
        "chunks": os.path.join(root, "chunks"),
        "embeddings": os.path.join(root, "embeddings"),
        "vector_db": os.path.join(root, "vector_db"),
        "response_cache": os.path.join(root, "audios", "response_cache"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    touch_session(root)
    return dirs


def cleanup_old_sessions(
    base_dir=SESSIONS_ROOT,
    max_age_seconds=SESSION_TTL_SECONDS,
    active_session_id=None,
    now=None,
):
    """Delete expired session directories older than max_age_seconds."""
    if not os.path.isdir(base_dir):
        return 0

    current_time = time.time() if now is None else now
    removed = 0
    for entry in os.scandir(base_dir):
        if entry.name == active_session_id:
            continue
        if not entry.is_dir(follow_symlinks=False):
            continue
        heartbeat_path = os.path.join(entry.path, SESSION_HEARTBEAT_FILE)
        try:
            last_active = (
                os.path.getmtime(heartbeat_path)
                if os.path.exists(heartbeat_path)
                else entry.stat(follow_symlinks=False).st_mtime
            )
            if (current_time - last_active) >= max_age_seconds:
                shutil.rmtree(entry.path, ignore_errors=True)
                if not os.path.exists(entry.path):
                    removed += 1
        except OSError:
            continue
    return removed


def delete_session_data(session_dirs):
    """Delete all stored data for a single session."""
    root = session_dirs.get("root") if isinstance(session_dirs, dict) else None
    if root and os.path.isdir(root):
        shutil.rmtree(root, ignore_errors=True)


class GeminiTranscriptionError(RuntimeError):
    def __init__(self, original_exception):
        self.exception_type = type(original_exception).__name__
        self.status_code = _exception_status_code(original_exception)
        self.safe_message = _redact_sensitive_text(str(original_exception))
        self.friendly_message = format_friendly_gemini_error(self)
        super().__init__(self.safe_message)


def _exception_status_code(exc):
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def _redact_sensitive_text(text):
    from config import get_gemini_api_key

    try:
        api_key = get_gemini_api_key()
    except Exception:
        api_key = None
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", text)
    text = re.sub(r"AQ\.[0-9A-Za-z_.-]{16,}", "[REDACTED]", text)
    return re.sub(
        r"([?&](?:key|api_key)=)[^&\s'\"]+",
        r"\1[REDACTED]",
        text,
        flags=re.IGNORECASE,
    )


def format_friendly_gemini_error(exc):
    """Build a safe, user-friendly message with exception type and status code."""
    if isinstance(exc, GeminiTranscriptionError):
        error_type = exc.exception_type
        status_code = exc.status_code
        safe_message = exc.safe_message
    else:
        error_type = getattr(exc, "exception_type", type(exc).__name__)
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            status_code = _exception_status_code(exc)
        safe_message = getattr(exc, "safe_message", None)
        if safe_message is None:
            safe_message = _redact_sensitive_text(str(exc))

    meta = f"{error_type}, status {status_code}" if status_code is not None else error_type
    if status_code == 429:
        return (
            f"The AI service has temporarily hit its usage quota or rate limit. "
            f"Please wait a minute and try again. ({meta})"
        )
    if status_code == 503:
        return (
            f"The AI service is currently busy or temporarily unavailable. "
            f"Please try again in a few moments. ({meta})"
        )
    if status_code in {408, 504} or error_type in {"TimeoutError", "FuturesTimeoutError"}:
        return (
            f"The AI request timed out because the service took too long to respond. "
            f"Please try again. ({meta})"
        )
    if status_code in {401, 403}:
        return (
            f"The AI service could not authenticate this request. "
            f"Please check the server configuration. ({meta})"
        )
    if safe_message:
        return f"Request failed ({meta}): {safe_message}"
    return f"Request failed ({meta})."


def generate_content_with_timeout(client, model, contents, timeout_seconds=CHAT_TIMEOUT_SECONDS):
    """Run generate_content with a hard wall-clock timeout so the UI never hangs."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        client.models.generate_content,
        model=model,
        contents=contents,
    )
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(
            f"Gemini request timed out after {timeout_seconds} seconds."
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _log_gemini_exception(model, exc):
    details = "".join(
        traceback.format_exception(type(exc), exc, exc.__traceback__)
    )
    logger.error(
        "Gemini request failed for %s (type=%s, status=%s):\n%s",
        model,
        type(exc).__name__,
        _exception_status_code(exc),
        _redact_sensitive_text(details),
    )


def _generate_transcription_with_retry(client, model, uploaded, prompt):
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model=model,
                contents=[uploaded, prompt],
            )
        except Exception as exc:
            status_code = _exception_status_code(exc)
            _log_gemini_exception(model, exc)
            if status_code not in {429, 503} or attempt == 2:
                raise
            time.sleep(1 + attempt)


def transcribe_audio_gemini(audio_path, transcript_json_path, text_txt_path, status_callback=None):
    """Transcribe audio instantly using Gemini Flash Audio API on Google Cloud (0% server CPU)."""
    if status_callback:
        status_callback("Uploading audio to Gemini Flash for instant cloud transcription…")
        
    from google import genai
    from config import get_gemini_api_key, get_gemini_model
    
    client = genai.Client(api_key=get_gemini_api_key())
    try:
        uploaded = client.files.upload(file=audio_path)
    except Exception as exc:
        _log_gemini_exception("file upload", exc)
        raise GeminiTranscriptionError(exc) from None
    
    if status_callback:
        status_callback("Transcribing with Gemini Flash AI…")
        
    prompt = (
        "Generate an accurate, comprehensive transcript of this entire audio file. "
        "Return ONLY the transcribed spoken text. Do not add summaries, conversational remarks, timestamps, or markdown headings."
    )
    
    model = get_gemini_model()
    try:
        response = _generate_transcription_with_retry(
            client, model, uploaded, prompt
        )
    except Exception as exc:
        raise GeminiTranscriptionError(exc) from None
    if not response or not response.text:
        err = RuntimeError(f"{model} returned no transcript text.")
        _log_gemini_exception(model, err)
        raise GeminiTranscriptionError(err)
    full_text = response.text.strip()

    # Save transcript JSON & text
    video_name = os.path.basename(audio_path).replace(".mp3", ".mp4")
    transcript = {
        "video_name": video_name,
        "segments": [{"start": 0.0, "end": 0.0, "text": full_text}]
    }
    with open(transcript_json_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=4, ensure_ascii=False)
        
    with open(text_txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)
        
    if status_callback:
        status_callback("⚡ Transcription completed in seconds via Gemini Flash!")
        
    return full_text

def transcribe_audio(
    audio_path,
    transcript_json_path,
    text_txt_path,
    model_name="gemini",
    status_callback=None,
    allow_local_fallback=False,
):
    """Transcribe audio using Gemini Flash (default, instant) or local OpenAI Whisper."""
    local_whisper_available = is_local_whisper_available()
    use_local_whisper = (
        local_whisper_available and "gemini" not in str(model_name).lower()
    )
    if not use_local_whisper:
        try:
            return transcribe_audio_gemini(audio_path, transcript_json_path, text_txt_path, status_callback)
        except Exception as exc:
            if not isinstance(exc, GeminiTranscriptionError):
                _log_gemini_exception("transcription", exc)
            if not (allow_local_fallback and local_whisper_available):
                if isinstance(exc, GeminiTranscriptionError):
                    raise
                raise GeminiTranscriptionError(exc) from None
            if status_callback:
                status_callback("Gemini transcription failed; falling back to Whisper base…")
            model_name = "base"

    get_ffmpeg_executable()  # Ensure ffmpeg dir is in PATH for Whisper
    if status_callback:
        status_callback(f"Loading Whisper model '{model_name}' on CPU...")
    
    import whisper

    model = whisper.load_model(model_name)
    
    if status_callback:
        status_callback("Transcribing audio content with Whisper...")
        
    result = model.transcribe(audio_path, fp16=torch.cuda.is_available())
    
    # Save transcript JSON (with segments)
    video_name = os.path.basename(audio_path).replace(".mp3", ".mp4")
    transcript = {
        "video_name": video_name,
        "segments": []
    }
    for seg in result.get("segments", []):
        transcript["segments"].append({
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip()
        })
        
    with open(transcript_json_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=4, ensure_ascii=False)
        
    # Save raw transcript text
    full_text = result.get("text", "").strip()
    with open(text_txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)
        
    if status_callback:
        status_callback("Transcription completed successfully.")
    
    # Free Whisper memory immediately
    del model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return full_text

def chunk_text(text_txt_path, chunk_json_path, status_callback=None):
    """Split text into overlapping chunks."""
    if status_callback:
        status_callback("Splitting transcript into text chunks...")
        
    file_name = os.path.basename(text_txt_path)
    
    with open(text_txt_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = text_splitter.split_text(text)
    chunk_data = []
    for i, chunk in enumerate(chunks):
        chunk_data.append({
            "chunk_id": i + 1,
            "source_file": file_name,
            "text": chunk
        })
        
    with open(chunk_json_path, "w", encoding="utf-8") as f:
        json.dump(chunk_data, f, ensure_ascii=False, indent=4)
        
    if status_callback:
        status_callback(f"Created {len(chunk_data)} chunks from {file_name}.")

def rebuild_embeddings_and_index(
    status_callback=None,
    embed_model=None,
    chunk_folder=None,
    embeddings_folder=None,
    vector_db_folder=None,
):
    """Generate embeddings for all chunks and create/update FAISS Index."""
    chunk_folder = chunk_folder or CHUNK_FOLDER
    embeddings_folder = embeddings_folder or EMBEDDINGS_FOLDER
    vector_db_folder = vector_db_folder or VECTOR_DB_FOLDER
    os.makedirs(chunk_folder, exist_ok=True)
    os.makedirs(embeddings_folder, exist_ok=True)
    os.makedirs(vector_db_folder, exist_ok=True)

    if status_callback:
        status_callback("Loading all chunk files...")
        
    all_metadata = []
    all_texts = []
    
    chunk_files = sorted([f for f in os.listdir(chunk_folder) if f.endswith(".json")])
    
    for chunk_file in chunk_files:
        with open(os.path.join(chunk_folder, chunk_file), "r", encoding="utf-8") as f:
            chunks = json.load(f)
        for chunk in chunks:
            all_texts.append(chunk["text"])
            all_metadata.append({
                "chunk_id": chunk["chunk_id"],
                "source_file": chunk["source_file"],
                "text": chunk["text"]
            })
            
    if not all_texts:
        if status_callback:
            status_callback("No chunk text found to build index.")
        return
        
    if status_callback:
        status_callback(f"Generating embeddings for {len(all_texts)} total chunks...")
        
    if embed_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    
    embeddings = embed_model.encode(
        all_texts,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    
    # Save embeddings
    npy_path = os.path.join(embeddings_folder, "embeddings.npy")
    meta_path = os.path.join(embeddings_folder, "metadata.json")
    np.save(npy_path, embeddings)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=4)
        
    if status_callback:
        status_callback("Updating FAISS index...")
        
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    
    faiss.write_index(index, os.path.join(vector_db_folder, "faiss_index.bin"))
    shutil.copy(meta_path, os.path.join(vector_db_folder, "metadata.json"))
    
    if status_callback:
        status_callback("FAISS index rebuilt and saved successfully.")

def ingest_video(video_path, whisper_model="gemini", status_callback=None, session_dirs=None):
    """Run full ingestion pipeline for a new video."""
    video_folder = session_dirs["videos"] if session_dirs else VIDEO_FOLDER
    audio_folder = session_dirs["audios"] if session_dirs else AUDIO_FOLDER
    transcript_folder = session_dirs["transcripts"] if session_dirs else TRANSCRIPT_FOLDER
    text_folder = session_dirs["texts"] if session_dirs else TEXT_FOLDER
    chunk_folder = session_dirs["chunks"] if session_dirs else CHUNK_FOLDER
    embeddings_folder = session_dirs["embeddings"] if session_dirs else EMBEDDINGS_FOLDER
    vector_db_folder = session_dirs["vector_db"] if session_dirs else VECTOR_DB_FOLDER

    video_filename = sanitize_filename(os.path.basename(video_path))
    base_name = os.path.splitext(video_filename)[0]
    
    audio_path = os.path.join(audio_folder, f"{base_name}.mp3")
    transcript_json_path = os.path.join(transcript_folder, f"{base_name}.json")
    text_txt_path = os.path.join(text_folder, f"{base_name}.txt")
    chunk_json_path = os.path.join(chunk_folder, f"{base_name}_chunks.json")
    
    # Copy video file to videos directory if not already there
    dest_video_path = os.path.join(video_folder, video_filename)
    if os.path.abspath(video_path) != os.path.abspath(dest_video_path):
        if status_callback:
            status_callback(f"Copying video {video_filename} to workspace...")
        shutil.copy(video_path, dest_video_path)
        
    # Execute stages
    extract_audio(dest_video_path, audio_path, status_callback)
    transcribe_audio(
        audio_path,
        transcript_json_path,
        text_txt_path,
        model_name=whisper_model,
        status_callback=status_callback,
        allow_local_fallback=is_local_whisper_available(),
    )
    chunk_text(text_txt_path, chunk_json_path, status_callback)
    rebuild_embeddings_and_index(
        status_callback=status_callback,
        chunk_folder=chunk_folder,
        embeddings_folder=embeddings_folder,
        vector_db_folder=vector_db_folder,
    )
    
    if status_callback:
        status_callback(f"✅ Video '{video_filename}' processed and indexed successfully!")
