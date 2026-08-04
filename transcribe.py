import os
import json
import whisper

# =====================================
# CONFIGURATION
# =====================================

AUDIO_FOLDER = "audios"
OUTPUT_FOLDER = "transcripts"

MODEL_NAME = "medium"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("=" * 60)
print("Loading Whisper model...")
model = whisper.load_model(MODEL_NAME)
print("Whisper model loaded!")
print("=" * 60)

audio_files = [
    f for f in os.listdir(AUDIO_FOLDER)
    if f.endswith(".mp3")
]

for audio in audio_files:

    audio_path = os.path.join(AUDIO_FOLDER, audio)

    print(f"\nTranscribing: {audio}")

    result = model.transcribe(audio_path)

    transcript = {
        "video_name": audio.replace(".mp3", ".mp4"),
        "segments": []
    }

    for seg in result["segments"]:

        transcript["segments"].append({
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip()
        })

    output_path = os.path.join(
        OUTPUT_FOLDER,
        audio.replace(".mp3", ".json")
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=4, ensure_ascii=False)

    print(f"Saved -> {output_path}")

print("\nAll videos transcribed successfully!")