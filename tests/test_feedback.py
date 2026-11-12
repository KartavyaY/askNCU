from fastapi.testclient import TestClient

from askncu.api.deps import get_feedback_client
from askncu.api.main import app
from askncu_core.errors import ServiceError
from tests.fakes import FakeFeedbackClient

GOOD = {
    "rating": "down",
    "question": "BCA fee?",
    "answer": "It is X [1].",
    "sources": [{"n": 1, "label": "FAQ_NCU, p.5"}],
}


def _client(fake):
    app.dependency_overrides[get_feedback_client] = lambda: fake
    return TestClient(app)


def test_feedback_route_forwards_to_service():
    fake = FakeFeedbackClient()
    try:
        r = _client(fake).post("/feedback", json={**GOOD, "question": "  BCA fee?  "})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200
    assert r.json() == {"ok": True}
    (item,) = fake.saved
    assert item.rating == "down"
    assert item.question == "BCA fee?"  # stripped, as before
    assert item.sources[0].n == 1
    assert item.sources[0].label == "FAQ_NCU, p.5"


def test_feedback_route_rejects_bad_input():
    fake = FakeFeedbackClient()
    try:
        client = _client(fake)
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
    assert fake.saved == []


def test_service_error_gives_friendly_503():
    try:
        r = _client(FakeFeedbackClient(ServiceError("busy"))).post("/feedback", json=GOOD)
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 503
    assert r.json() == {"detail": "Couldn't save feedback, try again."}
