"""Store 👍/👎 feedback on answers in SQLite (data/askncu.db)."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL
)
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    # One short-lived connection per call: FastAPI runs sync routes in a threadpool.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(_SCHEMA)
    except Exception:
        conn.close()
        raise
    return conn


def save_feedback(
    db_path: Path, *, rating: str, question: str, answer: str, sources: list[dict[str, Any]]
) -> int:
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO feedback (created_at, rating, question, answer, sources) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(UTC).isoformat(timespec="seconds"),
                rating,
                question,
                answer,
                json.dumps(sources, ensure_ascii=False),
            ),
        )
        return int(cur.lastrowid)


def recent_feedback(db_path: Path, *, rating: str | None = None, limit: int = 50) -> list[dict]:
    """Newest first. Used by the admin feedback view (phase 4).

    Rows are untrusted text posted by anyone on the network: escape them when shown.
    """
    if not db_path.exists():
        return []
    sql = "SELECT * FROM feedback"
    params: list[Any] = []
    if rating:
        sql += " WHERE rating = ?"
        params.append(rating)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [{**dict(r), "sources": json.loads(r["sources"])} for r in rows]
