"""FastAPI entry point.

Run locally:      uv run uvicorn askncu.api.main:app --reload
Run on campus:    uv run uvicorn askncu.api.main:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI

from askncu.api.routes import router

app = FastAPI(title="askNCU")
app.include_router(router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
