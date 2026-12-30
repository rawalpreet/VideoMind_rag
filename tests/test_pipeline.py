import logging
from importlib.machinery import ModuleSpec
from types import SimpleNamespace

import pytest

import config
import pipeline


class FakeApiError(Exception):
    def __init__(self, status_code, message):
        self.status_code = status_code
        super().__init__(message)


@pytest.mark.parametrize("allow_local_fallback", [False, True])
def test_gemini_failure_does_not_fall_back_when_disabled(monkeypatch, allow_local_fallback):
    monkeypatch.setattr(pipeline, "is_local_whisper_available", lambda: False)

    def fail_transcription(*args, **kwargs):
        raise OSError("API unavailable")

    monkeypatch.setattr(pipeline, "transcribe_audio_gemini", fail_transcription)

    with pytest.raises(pipeline.GeminiTranscriptionError) as error:
        pipeline.transcribe_audio(
            "audio.mp3",
            "transcript.json",
            "transcript.txt",
            allow_local_fallback=allow_local_fallback,
        )

    assert error.value.exception_type == "OSError"
    assert error.value.status_code is None
    assert "API unavailable" in error.value.safe_message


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


@pytest.mark.parametrize("status_code", [429, 503])
def test_gemini_retries_transient_errors_with_backoff(monkeypatch, status_code):
    attempts = []
    delays = []

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts.append(kwargs["model"])
            if len(attempts) == 1:
                raise FakeApiError(status_code, "temporary unavailable")
            return SimpleNamespace(text="transcript")

    monkeypatch.setattr(pipeline.time, "sleep", delays.append)
    result = pipeline._generate_transcription_with_retry(
        SimpleNamespace(models=FakeModels()), "gemini-3.5-flash", "audio", "prompt"
    )

    assert result.text == "transcript"
    assert attempts == ["gemini-3.5-flash", "gemini-3.5-flash"]
    assert delays == [1]


def test_gemini_does_not_retry_non_transient_errors(monkeypatch):
    attempts = []
    delays = []

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts.append(kwargs["model"])
            raise FakeApiError(400, "bad request")

    monkeypatch.setattr(pipeline.time, "sleep", delays.append)
    with pytest.raises(FakeApiError):
        pipeline._generate_transcription_with_retry(
            SimpleNamespace(models=FakeModels()), "gemini-3.5-flash", "audio", "prompt"
        )

    assert attempts == ["gemini-3.5-flash"]
    assert delays == []


def test_gemini_reports_final_exception_type_status_and_redacts_key(monkeypatch, caplog):
    from google import genai

    secret = "AQ.test-sensitive-key-value"
    attempts = []
    delays = []

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts.append(kwargs["model"])
            raise FakeApiError(503, f"request failed with {secret}")

    class FakeFiles:
        def upload(self, file):
            return "uploaded-audio"

    fake_client = SimpleNamespace(models=FakeModels(), files=FakeFiles())
    monkeypatch.setattr(config, "get_gemini_api_key", lambda: secret)
    monkeypatch.setattr(genai, "Client", lambda api_key: fake_client)
    monkeypatch.setattr(pipeline.time, "sleep", delays.append)

    caplog.set_level(logging.ERROR, logger=pipeline.__name__)
    with pytest.raises(pipeline.GeminiTranscriptionError) as error:
        pipeline.transcribe_audio_gemini("audio.mp3", "transcript.json", "transcript.txt")

    assert attempts == ["gemini-3.5-flash", "gemini-3.5-flash", "gemini-3.5-flash"]
    assert delays == [1, 2]
    assert error.value.exception_type == "FakeApiError"
    assert error.value.status_code == 503
    assert secret not in error.value.safe_message
    assert secret not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_redact_sensitive_text_masks_known_key_patterns(monkeypatch):
    monkeypatch.setattr(config, "get_gemini_api_key", lambda: "custom-secret-token")

    sample = (
        "key=custom-secret-token "
        "https://example.com?key=another-key&foo=bar "
        "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123456 "
        "AQ.AbCdEfGhIjKlMnOpQrStUvWx"
    )
    redacted = pipeline._redact_sensitive_text(sample)

    assert "custom-secret-token" not in redacted
    assert "another-key" not in redacted
    assert "AIzaSy" not in redacted
    assert "AQ.AbCdEf" not in redacted
    assert "foo=bar" in redacted
