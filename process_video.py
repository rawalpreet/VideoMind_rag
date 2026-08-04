import os
import subprocess

VIDEO_FOLDER = "videos"
AUDIO_FOLDER = "audios"

os.makedirs(AUDIO_FOLDER, exist_ok=True)

video_files = os.listdir(VIDEO_FOLDER)

for file in video_files:

    video_path = os.path.join(VIDEO_FOLDER, file)

    if not os.path.isfile(video_path):
        continue

    file_name = os.path.splitext(file)[0]

    audio_path = os.path.join(AUDIO_FOLDER, file_name + ".mp3")

    print("=" * 60)
    print("Converting:")
    print(video_path)
    print("->")
    print(audio_path)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "libmp3lame",
            "-q:a",
            "2",
            audio_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

print("\nAll videos converted successfully.")