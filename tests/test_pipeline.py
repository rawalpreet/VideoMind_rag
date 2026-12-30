import pytest

import pipeline


def test_gemini_failure_does_not_fall_back_when_disabled(monkeypatch):
    def fail_transcription(*args, **kwargs):
        raise OSError("API unavailable")

    monkeypatch.setattr(pipeline, "transcribe_audio_gemini", fail_transcription)

    with pytest.raises(RuntimeError, match="Gemini transcription failed"):
        pipeline.transcribe_audio(
            "audio.mp3",
            "transcript.json",
            "transcript.txt",
            allow_local_fallback=False,
        )
