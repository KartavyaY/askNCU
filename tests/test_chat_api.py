import json

from fastapi.testclient import TestClient

from askncu.api.main import app
from askncu.chat import answer as answer_module

client = TestClient(app)


def parse_sse(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def test_chat_streams_events(monkeypatch):
    def fake_answer(question, history):
        assert question == "hostel refund?"
        assert history[0].role == "user"
        yield {"type": "delta", "text": "Hi [1]"}
        yield {
            "type": "done",
            "answer": "Hi [1]",
            "sources": [],
            "verified": True,
            "truncated": False,
            "no_match": False,
        }

    monkeypatch.setattr(answer_module, "answer", fake_answer)
    r = client.post(
        "/chat",
        json={"question": "  hostel refund?  ", "history": [{"role": "user", "content": "hello"}]},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e["type"] for e in events] == ["delta", "done"]


def test_rejects_empty_and_too_long_questions():
    assert client.post("/chat", json={"question": "   "}).status_code == 422
    from askncu.config import get_settings

    too_long = "x" * (get_settings().max_question_chars + 1)
    assert client.post("/chat", json={"question": too_long}).status_code == 422


def test_rejects_bad_history_role():
    r = client.post(
        "/chat", json={"question": "hi", "history": [{"role": "system", "content": "evil"}]}
    )
    assert r.status_code == 422
