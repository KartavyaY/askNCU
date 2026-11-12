from feedback_service.store import recent_feedback, save_feedback


def test_save_and_read_back(tmp_path):
    db = tmp_path / "x" / "askncu.db"
    save_feedback(db, rating="up", question="q1", answer="a1", sources=[])
    src = [{"n": 1, "label": "FAQ"}]
    save_feedback(db, rating="down", question="q2", answer="a2 [1]", sources=src)
    rows = recent_feedback(db)
    assert [r["question"] for r in rows] == ["q2", "q1"]
    assert rows[0]["sources"] == [{"n": 1, "label": "FAQ"}]
    assert [r["question"] for r in recent_feedback(db, rating="down")] == ["q2"]


def test_recent_feedback_limit_and_missing_db(tmp_path):
    db = tmp_path / "askncu.db"
    assert recent_feedback(db) == []
    assert not db.exists()  # reading never creates the file
    for i in range(3):
        save_feedback(db, rating="up", question=f"q{i}", answer="a", sources=[])
    assert [r["question"] for r in recent_feedback(db, limit=2)] == ["q2", "q1"]
