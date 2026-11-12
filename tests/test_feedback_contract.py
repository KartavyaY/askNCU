"""Monolith -> FeedbackClient -> real feedback service app (in process, tmp SQLite)."""

from fastapi.testclient import TestClient
from pydantic import SecretStr

from askncu.api import admin, auth
from askncu.api.deps import get_feedback_client
from askncu.api.main import app
from askncu.config import get_settings
from askncu_core.clients.feedback import FeedbackClient
from feedback_service.app import create_app
from feedback_service.settings import Settings as FeedbackSettings


def test_post_via_monolith_then_read_via_admin(settings, tmp_path):
    svc = TestClient(create_app(FeedbackSettings(_env_file=None, data_dir=tmp_path / "fb")))
    client = FeedbackClient(client=svc)
    s = settings.model_copy(
        update={
            "admin_password_hash": SecretStr(auth.hash_password("pw-for-tests")),
            "session_secret": SecretStr("k" * 40),
        }
    )
    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[get_feedback_client] = lambda: client
    try:
        web = TestClient(app)
        body = {
            "rating": "down",
            "question": "<b>fee?</b>",
            "answer": "X [1]",
            "sources": [{"n": 1, "label": "FAQ, p.2"}],
        }
        assert web.post("/feedback", json=body).json() == {"ok": True}
        h = {admin.CSRF_HEADER: "1"}
        login = web.post(
            "/admin/api/login", json={"username": "admin", "password": "pw-for-tests"}, headers=h
        )
        assert login.status_code == 200
        rows = web.get("/admin/api/feedback").json()["feedback"]
    finally:
        app.dependency_overrides.clear()
    assert [r["question"] for r in rows] == ["<b>fee?</b>"]
    assert rows[0]["sources"] == [{"n": 1, "label": "FAQ, p.2"}]
