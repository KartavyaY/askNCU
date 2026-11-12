import json

import pytest
from fastapi.testclient import TestClient

from askncu.api.main import app as default_app
from askncu.api.main import create_app
from askncu.chat import answer as answer_module
from askncu.config import Settings


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **{"metrics_enabled": False, "log_json": False, **kw})


def test_default_app_has_no_metrics_but_serves_health():
    client = TestClient(default_app)
    assert client.get("/metrics").status_code == 404
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").status_code == 200  # static mount still works


def test_metrics_enabled_serves_metrics_and_warns(caplog):
    with caplog.at_level("WARNING", logger="askncu.api.main"):
        app = create_app(_settings(metrics_enabled=True))
    assert any("without authentication" in r.message for r in caplog.records)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    r = client.get("/metrics")
    assert r.status_code == 200
    assert 'route="/health"' in r.text
    assert client.get("/").status_code == 200


def test_metrics_disabled_does_not_warn(caplog):
    with caplog.at_level("WARNING", logger="askncu.api.main"):
        create_app(_settings())
    assert not caplog.records


def test_chat_sse_streams_through_real_app_with_metrics(monkeypatch):
    def fake_answer(question, history):
        yield {"type": "delta", "text": "Hi"}
        yield {"type": "delta", "text": " there"}
        yield {
            "type": "done", "answer": "Hi there", "sources": [], "verified": True,
            "truncated": False, "no_match": False,
        }  # fmt: skip

    monkeypatch.setattr(answer_module, "answer", fake_answer)
    client = TestClient(create_app(_settings(metrics_enabled=True)))
    r = client.post("/chat", json={"question": "hi"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: ")]
    assert [e["type"] for e in events] == ["delta", "delta", "done"]
    assert r.headers["x-frame-options"] == "DENY"
    assert 'route="/chat",status="200"' in client.get("/metrics").text


def test_route_exception_counted_as_500():
    from fastapi.routing import APIRoute

    def boom():
        raise RuntimeError("boom")

    app = create_app(_settings(metrics_enabled=True))
    app.router.routes.insert(0, APIRoute("/boom", boom))  # ahead of the static mount
    client = TestClient(app)
    with pytest.raises(RuntimeError):
        client.get("/boom")
    assert 'route="/boom",status="500"' in client.get("/metrics").text
