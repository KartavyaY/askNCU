"""Gateway -> FeedbackClient -> real feedback service app (in process, tmp SQLite)."""

from fastapi.testclient import TestClient

from askncu_core.clients.feedback import FeedbackClient
from feedback_service.app import create_app
from feedback_service.settings import Settings as FeedbackSettings
from gateway_service import auth
from gateway_service.admin import CSRF_HEADER
from gateway_service.deps import get_feedback_client

from .helpers import build_app, make_settings


def test_post_via_gateway_then_read_via_admin(tmp_path):
    svc = TestClient(
        create_app(
            FeedbackSettings(_env_file=None, data_dir=tmp_path / "fb", allowed_hosts=["testserver"])
        )
    )
    client = FeedbackClient(client=svc)
    app = build_app(
        make_settings(
            admin_password_hash=auth.hash_password("pw-for-tests"), session_secret="k" * 40
        )
    )
    app.dependency_overrides[get_feedback_client] = lambda: client
    web = TestClient(app)
    body = {
        "rating": "down",
        "question": "<b>fee?</b>",
        "answer": "X [1]",
        "sources": [{"n": 1, "label": "FAQ, p.2"}],
    }
    assert web.post("/feedback", json=body).json() == {"ok": True}
    h = {CSRF_HEADER: "1"}
    login = web.post(
        "/admin/api/login", json={"username": "admin", "password": "pw-for-tests"}, headers=h
    )
    assert login.status_code == 200
    rows = web.get("/admin/api/feedback").json()["feedback"]
    assert [r["question"] for r in rows] == ["<b>fee?</b>"]
    assert rows[0]["sources"] == [{"n": 1, "label": "FAQ, p.2"}]
