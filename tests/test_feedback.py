from fastapi.testclient import TestClient

from askncu.api.main import app
from askncu.config import get_settings
from askncu.feedback import recent_feedback, save_feedback


def test_save_and_read_back(tmp_path):
    db = tmp_path / "x" / "askncu.db"
    save_feedback(db, rating="up", question="q1", answer="a1", sources=[])
    src = [{"n": 1, "label": "FAQ"}]
    save_feedback(db, rating="down", question="q2", answer="a2 [1]", sources=src)
    rows = recent_feedback(db)
    assert [r["question"] for r in rows] == ["q2", "q1"]
    assert rows[0]["sources"] == [{"n": 1, "label": "FAQ"}]
    assert [r["question"] for r in recent_feedback(db, rating="down")] == ["q2"]


def _client(settings):
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_feedback_route_stores_row(settings):
    try:
        client = _client(settings)
        r = client.post(
            "/feedback",
            json={
                "rating": "down",
                "question": "BCA fee?",
                "answer": "It is X [1].",
                "sources": [{"n": 1, "label": "FAQ_NCU, p.5"}],
            },
        )
        assert r.status_code == 200
        assert r.json() == {"ok": True}
    finally:
        app.dependency_overrides.clear()
    rows = recent_feedback(settings.db_path)
    assert rows[0]["rating"] == "down"
    assert rows[0]["sources"][0]["label"] == "FAQ_NCU, p.5"


def test_feedback_route_rejects_bad_input(settings):
    try:
        client = _client(settings)
        base = {"rating": "up", "question": "q", "answer": "a"}
        assert client.post("/feedback", json={**base, "rating": "meh"}).status_code == 422
        assert client.post("/feedback", json={**base, "question": ""}).status_code == 422
        assert client.post("/feedback", json={**base, "answer": "x" * 20001}).status_code == 422
        assert client.post("/feedback", json={**base, "question": "x" * 4001}).status_code == 422
        assert client.post("/feedback", json={**base, "question": "   "}).status_code == 422
        assert client.post("/feedback", json={**base, "answer": " \n "}).status_code == 422
        for bad in (
            {"n": 1},
            {"n": 1, "label": "x" * 501},
            {"n": "one", "label": "s"},
            {"n": 0, "label": "s"},
        ):
            assert client.post("/feedback", json={**base, "sources": [bad]}).status_code == 422
        many = [{"n": i, "label": "s"} for i in range(51)]
        assert client.post("/feedback", json={**base, "sources": many}).status_code == 422
    finally:
        app.dependency_overrides.clear()
    assert not settings.db_path.exists()


def test_recent_feedback_limit_and_missing_db(tmp_path):
    db = tmp_path / "askncu.db"
    assert recent_feedback(db) == []
    assert not db.exists()  # reading never creates the file
    for i in range(3):
        save_feedback(db, rating="up", question=f"q{i}", answer="a", sources=[])
    assert [r["question"] for r in recent_feedback(db, limit=2)] == ["q2", "q1"]
