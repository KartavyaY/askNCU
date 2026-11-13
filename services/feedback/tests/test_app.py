import pytest
from fastapi.testclient import TestClient

from askncu_core.http import INTERNAL_HEADER
from feedback_service.app import create_app
from feedback_service.settings import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "data", allowed_hosts=["testserver"])


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings), headers={INTERNAL_HEADER: "1"})


GOOD = {"rating": "down", "question": "BCA fee?", "answer": "X [1]", "sources": []}


def test_db_path_is_data_dir_askncu_db(settings, tmp_path):
    assert settings.db_path == tmp_path / "data" / "askncu.db"
    assert Settings(_env_file=None).db_path.as_posix() == "data/askncu.db"


def test_health_and_metrics(monkeypatch, tmp_path):
    monkeypatch.delenv("FEEDBACK_METRICS_ENABLED", raising=False)  # the default is on
    settings = Settings(_env_file=None, data_dir=tmp_path, allowed_hosts=["testserver"])
    assert settings.metrics_enabled is True
    client = TestClient(create_app(settings), headers={INTERNAL_HEADER: "1"})
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/metrics")  # on by default (internal service)
    assert r.status_code == 200
    assert 'route="/health"' in r.text


def test_post_returns_id_and_get_reads_back(client):
    r = client.post("/feedback", json={**GOOD, "question": "  BCA fee?  "})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "id": 1}
    client.post("/feedback", json={**GOOD, "rating": "up", "question": "q2"})
    down = client.get("/feedback").json()["feedback"]  # default: down
    assert [f["question"] for f in down] == ["BCA fee?"]
    assert set(down[0]) == {"id", "created_at", "rating", "question", "answer", "sources"}
    assert len(client.get("/feedback", params={"rating": "all"}).json()["feedback"]) == 2
    assert len(client.get("/feedback", params={"rating": "up"}).json()["feedback"]) == 1


def test_limit_bounds_and_bad_rating(client):
    assert client.get("/feedback", params={"limit": 0}).status_code == 422
    assert client.get("/feedback", params={"limit": 201}).status_code == 422
    assert client.get("/feedback", params={"rating": "meh"}).status_code == 422
    for i in range(3):
        client.post("/feedback", json={**GOOD, "question": f"q{i}"})
    assert len(client.get("/feedback", params={"limit": 2}).json()["feedback"]) == 2
    assert client.get("/feedback", params={"limit": 200}).status_code == 200


def test_validation_errors_are_422_and_nothing_is_stored(client, settings):
    for bad in (
        {**GOOD, "rating": "meh"},
        {**GOOD, "question": "   "},
        {**GOOD, "answer": "x" * 20001},
        {**GOOD, "sources": [{"n": 0, "label": "s"}]},
    ):
        assert client.post("/feedback", json=bad).status_code == 422
    assert not settings.db_path.exists()


def test_422_has_no_kind(client):
    assert "kind" not in client.post("/feedback", json={}).json()


def test_settings_use_feedback_prefix_only(monkeypatch, tmp_path):
    monkeypatch.setenv("METRICS_ENABLED", "false")  # the monolith's variable: ignored
    monkeypatch.setenv("FEEDBACK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FEEDBACK_LOG_JSON", "true")
    s = Settings(_env_file=None)
    assert s.metrics_enabled is True
    assert s.data_dir == tmp_path
    assert s.log_json is True


# ------------------------------------------------------------ internal guard


def test_post_without_the_internal_header_is_403_and_stores_nothing(settings):
    raw = TestClient(create_app(settings))  # no header, like a forged browser form
    r = raw.post("/feedback", json=GOOD)
    assert r.status_code == 403
    assert r.json() == {"kind": "error", "detail": "Missing internal request header."}
    assert raw.post("/feedback", json=GOOD, headers={INTERNAL_HEADER: "0"}).status_code == 403
    assert raw.get("/feedback", params={"rating": "all"}).json() == {"feedback": []}
    ok = raw.post("/feedback", json=GOOD, headers={INTERNAL_HEADER: "1"})
    assert ok.status_code == 200
    assert len(raw.get("/feedback", params={"rating": "all"}).json()["feedback"]) == 1


def test_bad_host_is_400(client):
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400
    assert client.post("/feedback", json=GOOD, headers={"host": "evil.example"}).status_code == 400


def test_health_and_metrics_need_no_header(settings):
    raw = TestClient(create_app(settings))
    assert raw.get("/health").status_code == 200
    assert raw.get("/metrics").status_code == 200


def test_default_allowed_hosts_include_the_compose_name(monkeypatch):
    monkeypatch.delenv("FEEDBACK_ALLOWED_HOSTS", raising=False)
    assert Settings(_env_file=None).allowed_hosts == ["127.0.0.1", "localhost", "feedback"]


def test_allowed_hosts_come_from_the_env_as_json(monkeypatch):
    monkeypatch.setenv("FEEDBACK_ALLOWED_HOSTS", '["fb.internal"]')
    assert Settings(_env_file=None).allowed_hosts == ["fb.internal"]
