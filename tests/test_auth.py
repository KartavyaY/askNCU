from askncu.api import auth
from askncu.config import Settings


def _settings(tmp_path, **kw) -> Settings:
    base = dict(
        _env_file=None,
        data_dir=tmp_path / "data",
        sources_dir=tmp_path / "sources",
        admin_username="admin",
        admin_password_hash=auth.hash_password("correct horse"),
        session_secret="s" * 40,
    )
    return Settings(**{**base, **kw})


def test_hash_and_verify():
    h = auth.hash_password("correct horse")
    assert "$" not in h and "#" not in h
    assert auth.verify_password("correct horse", h)
    assert not auth.verify_password("wrong", h)
    assert auth.hash_password("x") != auth.hash_password("x")  # salted


def test_malformed_hash_is_false_not_error():
    for bad in (
        "",
        "plain",
        "scrypt:1:2:3",
        "bcrypt:a:b:c:d:e",
        "scrypt:x:8:1:AA:AA",
        "scrypt:1099511627776:8:1:AAAA:AAAA",
    ):
        assert auth.verify_password("pw", bad) is False


def test_hash_survives_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD_HASH", raising=False)  # read only from the file
    monkeypatch.delenv("SESSION_SECRET", raising=False)
    h = auth.hash_password("pw from env")
    env = tmp_path / ".env"
    env.write_text(f"ADMIN_PASSWORD_HASH={h}\nSESSION_SECRET={'k' * 40}\n")
    s = Settings(_env_file=env)
    assert s.admin_password_hash.get_secret_value() == h
    assert auth.verify_password("pw from env", s.admin_password_hash.get_secret_value())


def test_session_round_trip_and_expiry(tmp_path):
    s = _settings(tmp_path, admin_session_hours=1)
    cookie = auth.make_session(s, now=1000.0)
    assert auth.check_session(cookie, s, now=1000.0 + 3599)
    assert not auth.check_session(cookie, s, now=1000.0 + 3601)


def test_tampered_or_foreign_sessions_rejected(tmp_path):
    s = _settings(tmp_path)
    cookie = auth.make_session(s)
    payload, sig = cookie.split(".")
    assert not auth.check_session(payload + "." + sig[:-2] + "AA", s)
    assert not auth.check_session("x" + cookie, s)
    assert not auth.check_session("", s)
    assert not auth.check_session(None, s)
    # Changing the secret or the password signs everyone out.
    assert not auth.check_session(cookie, _settings(tmp_path, session_secret="t" * 40))
    other_pw = _settings(tmp_path, admin_password_hash=auth.hash_password("new one"))
    assert not auth.check_session(cookie, other_pw)


def test_non_ascii_cookie_is_rejected(tmp_path):
    s = _settings(tmp_path)
    assert not auth.check_session("\xe9.\xe9", s)
    payload = auth.make_session(s).split(".")[0]
    assert not auth.check_session(payload + ".\u00e9", s)


def test_not_configured(tmp_path):
    assert not auth.admin_configured(_settings(tmp_path, admin_password_hash=""))
    assert not auth.admin_configured(_settings(tmp_path, session_secret="short"))
    s = _settings(tmp_path)
    cookie = auth.make_session(s)
    assert not auth.check_session(cookie, _settings(tmp_path, session_secret="short"))
