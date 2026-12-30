import os
import pipeline
from config import is_local_whisper_available

# =====================================
# CONFIGURATION
# =====================================

AUDIO_FOLDER = "audios"
OUTPUT_FOLDER = "transcripts"

LOCAL_WHISPER_AVAILABLE = is_local_whisper_available()
MODEL_NAME = "medium" if LOCAL_WHISPER_AVAILABLE else "gemini"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
TEXT_FOLDER = "texts"
os.makedirs(TEXT_FOLDER, exist_ok=True)

audio_files = [
    f for f in os.listdir(AUDIO_FOLDER)
    if f.endswith(".mp3")
]

for audio in audio_files:

    audio_path = os.path.join(AUDIO_FOLDER, audio)

    print(f"\nTranscribing: {audio}")

    output_path = os.path.join(
        OUTPUT_FOLDER,
        audio.replace(".mp3", ".json")
    )
    text_path = os.path.join(TEXT_FOLDER, audio.replace(".mp3", ".txt"))
    pipeline.transcribe_audio(
        audio_path,
        output_path,
        text_path,
        model_name=MODEL_NAME,
        allow_local_fallback=LOCAL_WHISPER_AVAILABLE,
    )

    print(f"Saved -> {output_path}")

print("\nAll videos transcribed successfully!")