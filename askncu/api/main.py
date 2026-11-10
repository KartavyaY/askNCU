"""FastAPI entry point.

Run locally:      uv run uvicorn askncu.api.main:app --reload
Run on campus:    uv run uvicorn askncu.api.main:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from askncu.api.routes import router

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(title="askNCU")
app.include_router(router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Mounted last so the API routes above win over static files.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
