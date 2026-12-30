from importlib.machinery import ModuleSpec

import pytest

import config
import pipeline


@pytest.mark.parametrize("allow_local_fallback", [False, True])
def test_gemini_failure_does_not_fall_back_when_disabled(monkeypatch, allow_local_fallback):
    monkeypatch.setattr(pipeline, "is_local_whisper_available", lambda: False)

    def fail_transcription(*args, **kwargs):
        raise OSError("API unavailable")

    monkeypatch.setattr(pipeline, "transcribe_audio_gemini", fail_transcription)

    with pytest.raises(RuntimeError, match="Gemini transcription failed"):
        pipeline.transcribe_audio(
            "audio.mp3",
            "transcript.json",
            "transcript.txt",
            allow_local_fallback=allow_local_fallback,
        )


def test_local_whisper_is_disabled_when_unset(monkeypatch):
    monkeypatch.delenv("ENABLE_LOCAL_WHISPER", raising=False)
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: None)

    assert config.is_local_whisper_enabled() is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), ("true", True), ("false", False)],
)
def test_local_whisper_setting_accepts_secret_values(monkeypatch, value, expected):
    monkeypatch.delenv("ENABLE_LOCAL_WHISPER", raising=False)
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: value)

    assert config.is_local_whisper_enabled() is expected


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_local_whisper_setting_accepts_environment_strings(monkeypatch, value, expected):
    monkeypatch.setenv("ENABLE_LOCAL_WHISPER", value)

    assert config.is_local_whisper_enabled() is expected


def test_requested_whisper_uses_gemini_when_not_available(monkeypatch):
    monkeypatch.setattr(pipeline, "is_local_whisper_available", lambda: False)
    calls = []

    def transcribe_with_gemini(*args, **kwargs):
        calls.append(True)
        return "short clip transcript"

    monkeypatch.setattr(pipeline, "transcribe_audio_gemini", transcribe_with_gemini)

    result = pipeline.transcribe_audio(
        "audio.mp3",
        "transcript.json",
        "transcript.txt",
        model_name="base",
    )

    assert result == "short clip transcript"
    assert calls == [True]


def test_local_whisper_requires_both_setting_and_installed_package(monkeypatch):
    monkeypatch.setenv("ENABLE_LOCAL_WHISPER", "true")
    installed_spec = ModuleSpec("whisper", loader=object(), origin="site-packages/whisper/__init__.py")
    monkeypatch.setattr(config, "find_spec", lambda name: installed_spec)

    assert config.is_local_whisper_available() is True

    monkeypatch.setattr(config, "find_spec", lambda name: None)
    assert config.is_local_whisper_available() is False

    monkeypatch.setattr(config, "find_spec", lambda name: ModuleSpec("whisper", loader=None))
    assert config.is_local_whisper_available() is False

    monkeypatch.setenv("ENABLE_LOCAL_WHISPER", "false")
    monkeypatch.setattr(config, "find_spec", lambda name: installed_spec)
    assert config.is_local_whisper_available() is False
