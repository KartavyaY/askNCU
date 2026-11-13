# askNCU

RAG chatbot that answers questions about NCU's FAQs and SOPs, with cited sources.
Classroom project; runs on the university's private network.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in GEMINI_API_KEY/GEMINI_MODEL (and optionally GROQ_* as fallback)
```

## Run

```bash
uv run uvicorn gateway_service.app:app --reload --no-proxy-headers
```

## Run with Docker Compose

```bash
scripts/seed_volumes.sh --hf-cache   # once: copy data/, sources/ and the bge-m3 model into the volumes
docker compose up --build -d         # gateway on http://127.0.0.1:8000
```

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

## Test

```bash
uv run pytest
```
