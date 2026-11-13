"""Admin sign-in: password hashing and signed session cookies (stdlib only).

Create the password hash for `.env` with:
    uv run python -m gateway_service.auth
"""

import base64
import getpass
import hashlib
import hmac
import secrets
import time

from gateway_service.settings import Settings

COOKIE_NAME = "askncu_admin"
COOKIE_PATH = "/admin"
MIN_SECRET_CHARS = 32

# scrypt cost. n=2**14, r=8 uses 16 MiB, inside hashlib's default 32 MiB limit.
_N, _R, _P = 2**14, 8, 1
_PREFIX = "scrypt"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    """`scrypt:n:r:p:salt:hash` — no `$` or `#`, so it's safe to paste into `.env`."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"{_PREFIX}:{_N}:{_R}:{_P}:{_b64(salt)}:{_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """False for a wrong password and for a missing or malformed hash (never raises)."""
    try:
        prefix, n, r, p, salt, digest = stored.split(":")
        if prefix != _PREFIX:
            return False
        expected = _unb64(digest)
        got = hashlib.scrypt(
            password.encode(),
            salt=_unb64(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
            maxmem=64 * 1024 * 1024,
        )
    except (ValueError, TypeError, MemoryError):
        return False
    return hmac.compare_digest(got, expected)


def admin_configured(settings: Settings) -> bool:
    return bool(settings.admin_password_hash.get_secret_value()) and (
        len(settings.session_secret.get_secret_value()) >= MIN_SECRET_CHARS
    )


def _signing_key(settings: Settings) -> bytes:
    # Keyed on the password hash too, so changing the password signs everyone out.
    secret = settings.session_secret.get_secret_value()
    pw_hash = settings.admin_password_hash.get_secret_value()
    return hashlib.sha256(f"{secret}\n{pw_hash}".encode()).digest()


def _sign(payload: str, settings: Settings) -> str:
    return _b64(hmac.new(_signing_key(settings), payload.encode(), hashlib.sha256).digest())


def make_session(settings: Settings, now: float | None = None) -> str:
    expires = int((time.time() if now is None else now) + settings.admin_session_hours * 3600)
    payload = f"{settings.admin_username}.{expires}.{secrets.token_hex(8)}"
    payload = _b64(payload.encode())
    return f"{payload}.{_sign(payload, settings)}"


def check_session(cookie: str | None, settings: Settings, now: float | None = None) -> bool:
    if not cookie or not admin_configured(settings):
        return False
    payload, _, signature = cookie.partition(".")
    if not signature or not cookie.isascii():  # compare_digest rejects non-ASCII str
        return False
    if not hmac.compare_digest(signature.encode(), _sign(payload, settings).encode()):
        return False
    try:
        username, expires, _nonce = _unb64(payload).decode().rsplit(".", 2)
        expires_at = int(expires)
    except ValueError:
        return False
    return (
        username == settings.admin_username and (time.time() if now is None else now) < expires_at
    )


def main() -> None:
    password = getpass.getpass("New admin password: ")
    if len(password) < 10:
        raise SystemExit("Use at least 10 characters.")
    if getpass.getpass("Repeat it: ") != password:
        raise SystemExit("The passwords don't match.")
    print("Add these lines to .env (keep it out of git):")
    print(f"ADMIN_PASSWORD_HASH={hash_password(password)}")
    print(f"SESSION_SECRET={secrets.token_urlsafe(32)}")
    print("(Keep your existing SESSION_SECRET if you already have one.)")


if __name__ == "__main__":
    main()
