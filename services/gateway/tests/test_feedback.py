import pytest
from fastapi.testclient import TestClient

from askncu_core.errors import ServiceError
from gateway_service.deps import get_feedback_client

from .helpers import FakeFeedbackClient, build_app

GOOD = {
    "rating": "down",
    "question": "BCA fee?",
    "answer": "It is X [1].",
    "sources": [{"n": 1, "label": "FAQ_NCU, p.5"}],
}


def _client(fake) -> TestClient:
    app = build_app()
    app.dependency_overrides[get_feedback_client] = lambda: fake
    return TestClient(app)


def test_feedback_route_forwards_to_service():
    fake = FakeFeedbackClient()
    r = _client(fake).post("/feedback", json={**GOOD, "question": "  BCA fee?  "})
    assert r.status_code == 200
    assert r.json() == {"ok": True}
    (item,) = fake.saved
    assert item.rating == "down"
    assert item.question == "BCA fee?"  # stripped, as before
    assert item.sources[0].n == 1
    assert item.sources[0].label == "FAQ_NCU, p.5"


def test_feedback_passes_the_socket_peer_not_the_browsers_header():
    fake = FakeFeedbackClient()
    r = _client(fake).post("/feedback", json=GOOD, headers={"X-Forwarded-For": "6.6.6.6"})
    assert r.status_code == 200
    assert fake.save_headers == [{"x-forwarded-for": "testclient"}]


def test_feedback_route_rejects_bad_input():
    fake = FakeFeedbackClient()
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
    assert fake.saved == []


def test_service_error_gives_friendly_503():
    r = _client(FakeFeedbackClient(ServiceError("busy"))).post("/feedback", json=GOOD)
    assert r.status_code == 503
    assert r.json() == {"detail": "Couldn't save feedback, try again."}


@pytest.mark.parametrize("method", ["GET", "HEAD", "PUT", "DELETE"])
def test_there_is_no_public_way_to_read_feedback(method):
    """Reading feedback is admin-only: only POST /feedback is public."""
    fake = FakeFeedbackClient()
    fake.rows = [{"rating": "down", "question": "secret", "answer": "a", "sources": []}]
    r = _client(fake).request(method, "/feedback")
    assert r.status_code in (404, 405)
    assert "secret" not in r.text
    assert fake.recent_calls == []
