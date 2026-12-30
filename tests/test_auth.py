from pathlib import Path

import auth
import config


def test_get_app_password_reads_env_and_secrets(monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: None)
    assert config.get_app_password() is None

    monkeypatch.setenv("APP_PASSWORD", "   ")
    monkeypatch.setattr(config, "_streamlit_secret", lambda name: "secret-pass")
    assert config.get_app_password() == "secret-pass"

    monkeypatch.setenv("APP_PASSWORD", "env-pass")
    assert config.get_app_password() == "env-pass"


def test_verify_password_uses_constant_time_compare_and_handles_unicode(monkeypatch):
    calls = []
    real_compare = auth.hmac.compare_digest

    def tracking_compare(left, right):
        calls.append((left, right))
        return real_compare(left, right)

    monkeypatch.setattr(auth.hmac, "compare_digest", tracking_compare)

    assert auth.verify_password("pässwörd-123", "pässwörd-123") is True
    assert auth.verify_password("wrong", "pässwörd-123") is False
    assert auth.verify_password("", "pässwörd-123") is False
    assert auth.verify_password("anything", "") is False
    assert auth.verify_password(None, "secret") is False
    assert len(calls) == 3
    assert all(isinstance(a, bytes) and isinstance(b, bytes) for a, b in calls)


def test_attempt_login_blocks_when_app_password_missing():
    state = {auth.AUTH_STATE_KEY: True}
    result = auth.attempt_login(state, "anything", None)

    assert result["ok"] is False
    assert result["status"] == "missing_config"
    assert auth.is_authenticated(state) is False


def test_attempt_login_delays_after_repeated_wrong_attempts():
    now = {"t": 100.0}
    sleeps = []
    state = {}

    def fake_now():
        return now["t"]

    def fake_sleep(seconds):
        sleeps.append(seconds)

    # First two failures have no delay
    r1 = auth.attempt_login(state, "bad1", "right", now_fn=fake_now, sleep_fn=fake_sleep)
    r2 = auth.attempt_login(state, "bad2", "right", now_fn=fake_now, sleep_fn=fake_sleep)
    assert r1["status"] == "invalid_password" and r1["delay_applied"] == 0.0
    assert r2["status"] == "invalid_password" and r2["delay_applied"] == 0.0
    assert sleeps == []

    # 3rd failure delays 1s and locks until t=101.0
    r3 = auth.attempt_login(state, "bad3", "right", now_fn=fake_now, sleep_fn=fake_sleep)
    assert r3["status"] == "invalid_password"
    assert r3["delay_applied"] == 1.0
    assert sleeps == [1.0]

    # Retry before cooldown expires is rejected immediately without checking password
    now["t"] = 100.4
    blocked = auth.attempt_login(state, "right", "right", now_fn=fake_now, sleep_fn=fake_sleep)
    assert blocked["ok"] is False
    assert blocked["status"] == "rate_limited"
    assert blocked["wait_seconds"] == 1
    assert auth.is_authenticated(state) is False

    # After cooldown expires, another wrong attempt escalates delay to 2s
    now["t"] = 101.0
    r4 = auth.attempt_login(state, "bad4", "right", now_fn=fake_now, sleep_fn=fake_sleep)
    assert r4["delay_applied"] == 2.0
    assert sleeps == [1.0, 2.0]

    # After cooldown expires, correct password succeeds and resets counters
    now["t"] = 103.5
    ok = auth.attempt_login(state, "right", "right", now_fn=fake_now, sleep_fn=fake_sleep)
    assert ok["ok"] is True
    assert auth.is_authenticated(state) is True
    assert state[auth.FAILED_ATTEMPTS_KEY] == 0
    assert state[auth.LOCKOUT_UNTIL_KEY] == 0.0


def test_login_delay_caps_at_maximum():
    assert auth.compute_login_delay(0) == 0.0
    assert auth.compute_login_delay(2) == 0.0
    assert auth.compute_login_delay(3) == 1.0
    assert auth.compute_login_delay(4) == 2.0
    assert auth.compute_login_delay(5) == 4.0
    assert auth.compute_login_delay(6) == 8.0
    assert auth.compute_login_delay(7) == 15.0
    assert auth.compute_login_delay(20) == 15.0


def test_sessions_stay_private_across_login_and_logout():
    state = {}
    deleted = []
    dirs = {"root": "sessions/fake"}

    ok1 = auth.attempt_login(state, "secret", "secret")
    assert ok1["ok"] is True
    first_session_id = state["session_id"]
    state["messages"].append({"role": "user", "content": "private question"})

    auth.logout_session(state, delete_fn=deleted.append, session_dirs=dirs)
    assert deleted == [dirs]
    assert auth.is_authenticated(state) is False
    assert "session_id" not in state
    assert "messages" not in state

    ok2 = auth.attempt_login(state, "secret", "secret")
    assert ok2["ok"] is True
    assert state["session_id"] != first_session_id
    assert state["messages"] == []


def test_auth_gate_blocks_app_before_resources_and_env_example_has_password():
    root = Path(__file__).resolve().parent.parent
    app_src = (root / "app.py").read_text(encoding="utf-8")
    env_example = (root / ".env.example").read_text(encoding="utf-8")

    assert "APP_PASSWORD=" in env_example
    gate_pos = app_src.index("render_auth_gate()")
    assert gate_pos < app_src.index("import torch")
    assert gate_pos < app_src.index("import pipeline")
    assert gate_pos < app_src.index("load_core_resources()")
    assert gate_pos < app_src.index("st.file_uploader(")
    assert gate_pos < app_src.index("st.chat_input(")
    assert gate_pos < app_src.index("generate_content_with_timeout(")
    assert "auth.logout_session(" in app_src
