from gateway_service import auth
from gateway_service.settings import Settings


def _settings(tmp_path, **kw) -> Settings:
    base = dict(
        _env_file=None,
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


def test_hash_survives_env_file(tmp_path):
    # Unprefixed names, read only from the file (the autouse fixture cleared the shell's).
    h = auth.hash_password("pw from env")
    env = tmp_path / ".env"
    env.write_text(f"ADMIN_PASSWORD_HASH={h}\nSESSION_SECRET={'k' * 40}\n")
    s = Settings(_env_file=env)
    assert s.admin_password_hash.get_secret_value() == h
    assert auth.verify_password("pw from env", s.admin_password_hash.get_secret_value())


def test_admin_names_load_unprefixed_from_the_environment(monkeypatch):
    """The user's existing .env sets these without the GATEWAY_ prefix."""
    h = auth.hash_password("pw from env")
    monkeypatch.setenv("ADMIN_USERNAME", "kartavya")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", h)
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    monkeypatch.setenv("ADMIN_SESSION_HOURS", "2")
    s = Settings(_env_file=None)
    assert s.admin_username == "kartavya"
    assert s.admin_password_hash.get_secret_value() == h
    assert s.session_secret.get_secret_value() == "e" * 40
    assert s.admin_session_hours == 2
    assert auth.admin_configured(s)


def test_init_arguments_beat_the_environment(monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "from-env")
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    s = Settings(_env_file=None, admin_username="from-init", session_secret="i" * 40)
    assert s.admin_username == "from-init"
    assert s.session_secret.get_secret_value() == "i" * 40


def test_prefixed_admin_env_names_are_not_read(monkeypatch):
    for name in ("USERNAME", "PASSWORD_HASH", "SESSION_SECRET", "SESSION_HOURS"):
        monkeypatch.setenv(f"GATEWAY_ADMIN_{name}", "x" * 40)
    monkeypatch.setenv("GATEWAY_SESSION_SECRET", "x" * 40)
    s = Settings(_env_file=None)
    assert s.admin_username == "admin" and s.admin_session_hours == 8
    assert not s.admin_password_hash.get_secret_value()
    assert not s.session_secret.get_secret_value()
    assert not auth.admin_configured(s)


def test_unprefixed_admin_env_names_are_read(monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "plain")
    monkeypatch.setenv("SESSION_SECRET", "p" * 40)
    s = Settings(_env_file=None)
    assert s.admin_username == "plain" and s.session_secret.get_secret_value() == "p" * 40


def test_other_settings_use_the_prefix(monkeypatch):
    monkeypatch.setenv("GATEWAY_CHAT_URL", "http://chat:1")
    monkeypatch.setenv("GATEWAY_WEB_DIR", "/app/web")
    monkeypatch.setenv("CHAT_URL", "http://wrong:1")  # the CLI's name, not the gateway's
    s = Settings(_env_file=None)
    assert s.chat_url == "http://chat:1" and str(s.web_dir) == "/app/web"


def test_defaults_and_no_metrics_setting():
    s = Settings(_env_file=None)
    assert (s.chat_url, s.search_url, s.llm_url) == (
        "http://127.0.0.1:8001", "http://127.0.0.1:8003", "http://127.0.0.1:8002",
    )  # fmt: skip
    assert (s.documents_url, s.feedback_url) == ("http://127.0.0.1:8004", "http://127.0.0.1:8005")
    assert (s.chat_connect_timeout_s, s.chat_timeout_s) == (5, 380)
    assert (s.feedback_timeout_s, s.documents_timeout_s, s.documents_write_timeout_s) == (
        5,
        30,
        660,
    )
    assert s.max_chat_body_bytes == 1024 * 1024 and s.admin_session_hours == 8
    assert not s.otel_exporter_otlp_endpoint and s.log_json is False
    assert not hasattr(s, "metrics_enabled")
    assert not hasattr(s, "url") and not hasattr(s, "timeout_s")


def test_chat_timeout_outlasts_the_chat_services_worst_case():
    from chat_service.settings import Settings as ChatSettings

    c = ChatSettings(_env_file=None)
    worst = (
        5 + c.search_timeout_s  # search connect is the client default
        + c.llm_connect_timeout_s + c.llm_read_timeout_s
    )  # fmt: skip
    assert Settings(_env_file=None).chat_timeout_s > worst


def test_documents_write_timeout_outlasts_the_services_worst_delete():
    from documents_service.settings import Settings as DocumentsSettings

    d = DocumentsSettings(_env_file=None)
    assert Settings(_env_file=None).documents_write_timeout_s > (
        5 + d.search_timeout_s + 5 + d.index_timeout_s
    )


def test_main_prints_the_two_env_lines(monkeypatch, capsys):
    answers = iter(["a long enough password", "a long enough password"])
    monkeypatch.setattr(auth.getpass, "getpass", lambda prompt="": next(answers))
    auth.main()
    out = capsys.readouterr().out
    lines = dict(
        line.split("=", 1) for line in out.splitlines() if line.startswith(("ADMIN_", "SESSION_"))
    )
    assert auth.verify_password("a long enough password", lines["ADMIN_PASSWORD_HASH"])
    assert len(lines["SESSION_SECRET"]) >= auth.MIN_SECRET_CHARS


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
