# askNCU

RAG chatbot that answers questions about NCU's FAQs and SOPs, with cited sources.
Classroom project; runs on the university's private network.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in GEMINI_API_KEY/GEMINI_MODEL (and optionally GROQ_* as fallback)
```

## Run as plain processes

Six services, each in its own terminal (internal ones on 127.0.0.1 only):

```bash
uv run uvicorn search_service.app:app --host 127.0.0.1 --port 8003
uv run uvicorn llm_service.app:app --host 127.0.0.1 --port 8002
uv run uvicorn documents_service.app:app --host 127.0.0.1 --port 8004
uv run uvicorn feedback_service.app:app --host 127.0.0.1 --port 8005
uv run uvicorn chat_service.app:app --host 127.0.0.1 --port 8001
uv run uvicorn gateway_service.app:app --port 8000 --no-proxy-headers
```

Open http://localhost:8000. Admin sign-in needs `ADMIN_PASSWORD_HASH` and `SESSION_SECRET` in `.env`
(`uv run python -m gateway_service.auth` prints both).

## Run with Docker Compose

```bash
scripts/seed_volumes.sh --hf-cache   # once: copy data/, sources/ and the bge-m3 model into the volumes
docker compose up --build -d         # gateway on http://127.0.0.1:8000
```

Stop it with `docker compose stop`. Never run `docker compose down -v` on the real project: the volumes hold the index, sources, OCR cache and feedback.

Only the gateway publishes a port (set `GATEWAY_BIND=0.0.0.0` in `.env` on the campus machine
and limit port 8000 to the campus network). Jaeger (16686), Prometheus
(9090) and Grafana (3000) are on `127.0.0.1` only. Stop host-run services before seeding, since
only the search service may open `data/chroma`. To run the CLIs and evals on the host, add the
loopback-only debug override (never on campus):

```bash
docker compose -f compose.yaml -f compose.debug.yaml up -d
uv run python evals/run_evals.py retrieval
```

End-to-end test (builds images, runs a throwaway `askncu-e2e` project with a stub LLM, about
1 minute once images are built):

```bash
ASKNCU_E2E=1 uv run pytest tests/e2e -m e2e
```

## Demo

[docs/DEMO.md](docs/DEMO.md): one question as a trace in Jaeger and on the Grafana dashboard.

## Test

```bash
uv run pytest
```
