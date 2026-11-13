"""Feedback service: POST/GET /feedback over SQLite.

Run: uv run uvicorn feedback_service.app:app --host 127.0.0.1 --port 8005
Request bodies (question/answer text) are never logged.
"""

from typing import Annotated, Literal

from fastapi import FastAPI, Query

from askncu_core.feedback import FeedbackIn
from askncu_core.http import add_internal_guard
from askncu_core.observability import setup_observability
from feedback_service import store
from feedback_service.settings import Settings, get_settings


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="askNCU feedback")

    @app.post("/feedback")
    def save(item: FeedbackIn) -> dict[str, bool | int]:
        row_id = store.save_feedback(
            settings.db_path,
            rating=item.rating,
            question=item.question,
            answer=item.answer,
            sources=[s.model_dump() for s in item.sources],
        )
        return {"ok": True, "id": row_id}

    @app.get("/feedback")
    def recent(
        rating: Literal["up", "down", "all"] = "down",
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, list[dict]]:
        rows = store.recent_feedback(
            settings.db_path, rating=None if rating == "all" else rating, limit=limit
        )
        return {"feedback": rows}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    setup_observability(
        app,
        service_name="feedback",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=settings.metrics_enabled,
        json_logs=settings.log_json,
    )
    add_internal_guard(app, settings.allowed_hosts)
    return app


app = create_app(get_settings())
