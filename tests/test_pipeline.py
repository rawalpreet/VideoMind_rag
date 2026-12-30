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

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    caplog.set_level(logging.ERROR, logger=pipeline.__name__)
    with pytest.raises(pipeline.GeminiTranscriptionError) as error:
        pipeline.transcribe_audio_gemini("audio.mp3", "transcript.json", "transcript.txt")

    assert attempts == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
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


def test_session_dirs_are_isolated_and_cleaned_up(tmp_path):
    first = pipeline.get_session_dirs("session_one_1234", base_dir=str(tmp_path))
    second = pipeline.get_session_dirs("session_two_5678", base_dir=str(tmp_path))

    assert first["root"] != second["root"]
    assert first["vector_db"] != second["vector_db"]
    assert first["texts"] != second["texts"]

    now = 10_000.0
    expired_heartbeat = tmp_path / "session_old_9999" / pipeline.SESSION_HEARTBEAT_FILE
    expired_heartbeat.parent.mkdir()
    expired_heartbeat.write_text("0", encoding="utf-8")
    fresh_heartbeat = tmp_path / "session_one_1234" / pipeline.SESSION_HEARTBEAT_FILE
    fresh_heartbeat.write_text(str(now), encoding="utf-8")
    active_heartbeat = tmp_path / "session_two_5678" / pipeline.SESSION_HEARTBEAT_FILE
    active_heartbeat.write_text("0", encoding="utf-8")

    import os
    os.utime(expired_heartbeat, (now - 8000, now - 8000))
    os.utime(fresh_heartbeat, (now - 100, now - 100))
    os.utime(active_heartbeat, (now - 8000, now - 8000))

    removed = pipeline.cleanup_old_sessions(
        base_dir=str(tmp_path),
        max_age_seconds=3600,
        active_session_id="session_two_5678",
        now=now,
    )

    assert removed == 1
    assert not expired_heartbeat.parent.exists()
    assert fresh_heartbeat.parent.exists()
    assert active_heartbeat.parent.exists()

    pipeline.delete_session_data(first)
    assert not fresh_heartbeat.parent.exists()
    assert active_heartbeat.parent.exists()


def test_sanitize_session_id_and_filename():
    assert pipeline.sanitize_session_id("abcDEF_123-456") == "abcDEF_123-456"
    with pytest.raises(ValueError):
        pipeline.sanitize_session_id("../escape")
    with pytest.raises(ValueError):
        pipeline.sanitize_session_id("short")

    assert pipeline.sanitize_filename("../../evil<script>.MP4") == "evil_script.mp4"
    assert pipeline.sanitize_filename("...").startswith("upload")


def test_rebuild_index_uses_session_directories(tmp_path):
    import json
    import numpy as np

    session_a = pipeline.get_session_dirs("session_alpha_11", base_dir=str(tmp_path))
    session_b = pipeline.get_session_dirs("session_beta_222", base_dir=str(tmp_path))

    chunk_path = tmp_path / "session_alpha_11" / "chunks" / "video_chunks.json"
    chunk_path.write_text(
        json.dumps([{"chunk_id": 1, "source_file": "video.txt", "text": "hello world"}]),
        encoding="utf-8",
    )

    class FakeEmbedModel:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

    pipeline.rebuild_embeddings_and_index(
        embed_model=FakeEmbedModel(),
        chunk_folder=session_a["chunks"],
        embeddings_folder=session_a["embeddings"],
        vector_db_folder=session_a["vector_db"],
    )

    assert (tmp_path / "session_alpha_11" / "vector_db" / "faiss_index.bin").exists()
    assert not (tmp_path / "session_beta_222" / "vector_db" / "faiss_index.bin").exists()


@pytest.mark.parametrize(
    ("exc", "expected_snippet"),
    [
        (FakeApiError(429, "quota exceeded"), "quota"),
        (FakeApiError(503, "overloaded"), "busy"),
        (TimeoutError("took too long"), "timed out"),
        (FakeApiError(403, "forbidden"), "authenticate"),
    ],
)
def test_format_friendly_gemini_error_messages(exc, expected_snippet):
    msg = pipeline.format_friendly_gemini_error(exc)
    assert expected_snippet in msg.lower()
    assert type(exc).__name__ in msg


def test_generate_content_with_timeout_returns_and_expires():
    import time

    fast_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda model, contents: SimpleNamespace(text="ok"))
    )
    assert pipeline.generate_content_with_timeout(fast_client, "m", "p", timeout_seconds=1).text == "ok"

    def slow_call(model, contents):
        time.sleep(0.5)
        return SimpleNamespace(text="late")

    slow_client = SimpleNamespace(models=SimpleNamespace(generate_content=slow_call))
    with pytest.raises(TimeoutError, match="timed out"):
        pipeline.generate_content_with_timeout(slow_client, "m", "p", timeout_seconds=0.05)


def test_public_readiness_config_and_app_invariants():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    streamlit_cfg = (root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    app_src = (root / "app.py").read_text(encoding="utf-8")

    assert "maxUploadSize = 50" in streamlit_cfg
    assert 'initial_sidebar_state="auto"' in app_src
    assert '[class*="st-"]' not in app_src
    assert "Material Symbols Rounded" in app_src
    assert "st.cache_resource.clear()" not in app_src
    assert "MAX_UPLOAD_SIZE_BYTES" in app_src
    assert "generate_content_with_timeout" in app_src
    assert "Powered by Gemini · FAISS · BGE-small" in app_src
    assert "get_gemini_model" in app_src
    assert '"gemini-3.5-flash"' not in app_src
    assert '"gemini-3.5-flash"' not in (root / "pipeline.py").read_text(encoding="utf-8")
    assert "GEMINI_MODEL=gemini-3.5-flash-lite" in (root / ".env.example").read_text(encoding="utf-8")


def test_get_gemini_model_reads_env_secrets_and_default(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: None)
    assert config.get_gemini_model() == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "   ")
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: "gemini-3.1-flash-lite")
    assert config.get_gemini_model() == "gemini-3.1-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-flash")
    assert config.get_gemini_model() == "gemini-custom-flash"


def test_transcribe_audio_gemini_uses_configured_model(monkeypatch, tmp_path):
    from google import genai

    seen_models = []

    class FakeModels:
        def generate_content(self, **kwargs):
            seen_models.append(kwargs["model"])
            return SimpleNamespace(text="hello from configured model")

    class FakeFiles:
        def upload(self, file):
            return "uploaded-audio"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setattr(config, "get_gemini_api_key", lambda: "fake-key")
    monkeypatch.setattr(genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels(), files=FakeFiles()))

    t_json = tmp_path / "transcript.json"
    t_txt = tmp_path / "transcript.txt"
    result = pipeline.transcribe_audio_gemini("audio.mp3", str(t_json), str(t_txt))

    assert result == "hello from configured model"
    assert seen_models == ["gemini-test-model"]
