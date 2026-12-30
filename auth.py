import hmac
import math
import time
import uuid

AUTH_STATE_KEY = "authenticated"
FAILED_ATTEMPTS_KEY = "failed_login_attempts"
LOCKOUT_UNTIL_KEY = "login_locked_until"

FREE_LOGIN_ATTEMPTS = 2
MAX_LOGIN_DELAY_SECONDS = 15.0

_PRIVATE_SESSION_KEYS = (
    "session_id",
    "messages",
    "last_cleanup_at",
)


def verify_password(entered_password, expected_password):
    """Compare entered and expected passwords in constant time."""
    if not isinstance(entered_password, str) or not isinstance(expected_password, str):
        return False
    if not expected_password:
        return False
    return hmac.compare_digest(
        entered_password.encode("utf-8"),
        expected_password.encode("utf-8"),
    )


def compute_login_delay(failed_attempts):
    """Return exponential backoff delay in seconds after repeated wrong attempts."""
    if failed_attempts <= FREE_LOGIN_ATTEMPTS:
        return 0.0
    exponent = failed_attempts - FREE_LOGIN_ATTEMPTS - 1
    return min(float(2 ** exponent), MAX_LOGIN_DELAY_SECONDS)


def is_authenticated(session_state):
    """Return True only when the current session is authenticated."""
    return bool(session_state.get(AUTH_STATE_KEY, False))


def get_remaining_lockout_seconds(session_state, *, now_fn=time.time):
    """Return remaining cooldown seconds if login is temporarily delayed."""
    locked_until = float(session_state.get(LOCKOUT_UNTIL_KEY, 0.0) or 0.0)
    remaining = locked_until - now_fn()
    if remaining <= 0:
        return 0
    return max(1, math.ceil(remaining))


def reset_private_session_state(session_state):
    """Start a fresh isolated session state with a new random session ID."""
    session_state["session_id"] = uuid.uuid4().hex
    session_state["messages"] = []
    session_state.pop("last_cleanup_at", None)


def attempt_login(
    session_state,
    entered_password,
    expected_password,
    *,
    now_fn=time.time,
    sleep_fn=time.sleep,
):
    """Validate a login attempt with constant-time comparison and backoff delay."""
    if not isinstance(expected_password, str) or not expected_password.strip():
        session_state[AUTH_STATE_KEY] = False
        return {
            "ok": False,
            "status": "missing_config",
            "error": "APP_PASSWORD is not configured.",
            "wait_seconds": 0,
            "delay_applied": 0.0,
        }

    now = now_fn()
    locked_until = float(session_state.get(LOCKOUT_UNTIL_KEY, 0.0) or 0.0)
    if now < locked_until:
        wait_seconds = max(1, math.ceil(locked_until - now))
        return {
            "ok": False,
            "status": "rate_limited",
            "error": (
                f"Too many wrong attempts. Please wait {wait_seconds} "
                f"second{'s' if wait_seconds != 1 else ''} before trying again."
            ),
            "wait_seconds": wait_seconds,
            "delay_applied": 0.0,
        }

    if verify_password(entered_password, expected_password.strip()):
        session_state[AUTH_STATE_KEY] = True
        session_state[FAILED_ATTEMPTS_KEY] = 0
        session_state[LOCKOUT_UNTIL_KEY] = 0.0
        reset_private_session_state(session_state)
        return {
            "ok": True,
            "status": "authenticated",
            "error": None,
            "wait_seconds": 0,
            "delay_applied": 0.0,
        }

    failed_attempts = int(session_state.get(FAILED_ATTEMPTS_KEY, 0) or 0) + 1
    session_state[FAILED_ATTEMPTS_KEY] = failed_attempts
    delay = compute_login_delay(failed_attempts)
    if delay > 0:
        session_state[LOCKOUT_UNTIL_KEY] = now + delay
        sleep_fn(delay)
        wait_seconds = max(1, math.ceil(delay))
        error = (
            f"Incorrect password. Delayed {wait_seconds} "
            f"second{'s' if wait_seconds != 1 else ''} after repeated wrong attempts."
        )
    else:
        session_state[LOCKOUT_UNTIL_KEY] = 0.0
        error = "Incorrect password. Please try again."

    return {
        "ok": False,
        "status": "invalid_password",
        "error": error,
        "wait_seconds": max(1, math.ceil(delay)) if delay > 0 else 0,
        "delay_applied": delay,
    }


def logout_session(session_state, delete_fn=None, session_dirs=None):
    """Clear auth and private session state, and remove session files when given."""
    if delete_fn is not None and session_dirs is not None:
        delete_fn(session_dirs)
    session_state[AUTH_STATE_KEY] = False
    for key in _PRIVATE_SESSION_KEYS:
        session_state.pop(key, None)
