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

## Test

```bash
uv run pytest
```
