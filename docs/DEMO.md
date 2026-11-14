# askNCU microservices demo

A five-minute walkthrough for the Microservices class: one question goes through four services, shows up as a single trace in Jaeger, and moves the numbers on the Grafana dashboard. The screenshots below are from the acceptance run on 2026-11-13 (Docker Desktop on a Mac, bge-m3 on CPU).

## Before the demo

```bash
docker compose up -d                       # already seeded: see README "Run with Docker Compose"
curl -s localhost:8000/health              # every service should say "ok"
```

Open three browser tabs:

| Tab | URL |
|---|---|
| askNCU | http://localhost:8000 |
| Jaeger | http://127.0.0.1:16686 |
| Grafana | http://127.0.0.1:3000/d/askncu-overview/askncu-overview |

Each real question uses one Gemini free-tier request. Many off-topic questions are free: 85% of the golden set's off-topic questions were stopped before the LLM on the original 26-chunk index, 55% since the 646-chunk course catalogue was added (2026-11-14).

## 1. Ask a question

Ask *"When was NCU established, and by whom?"*. The answer streams in, then is replaced by the verified version with a source chip (`FAQ_NCU, p.2`). Only citations the server checked against the retrieved chunks are shown.

![Cited answer in the chat page](demo/1-chat-answer.jpg)

Then ask something off-topic (*"Write a poem about the moon."*, from the golden set): the fixed "I can only answer questions about NCU's FAQs and SOPs" reply comes back without calling the LLM.

## 2. Follow it in Jaeger

In Jaeger, pick service **gateway**, operation **POST /chat**, and open the newest trace. One trace id covers the whole request.

4 services, 7 spans (the server spans below plus 3 httpx client spans):

```
gateway  POST /chat               2.1 s   (the browser's request)
└ chat   POST /chat               2.1 s
  ├ search POST /v1/search        0.25 s  (embed the question, hybrid retrieval, MIN_SCORE gate)
  └ llm    POST /v1/chat/stream   1.8 s   (Gemini, streamed; Groq is the fallback)
```

![The question as one trace across gateway, chat, search and llm](demo/2-jaeger-trace.jpg)

Points to make:
- The W3C `traceparent` header is passed on every hop by the OpenTelemetry httpx instrumentation, so the services need no tracing code of their own beyond `setup_observability`.
- Spans carry no question text, cookies or API keys (checked in M6 against the trace JSON and every container log).
- Retrieval is about a quarter of a second; almost all the time is the LLM.

## 3. Show the dashboard

The **askNCU overview** dashboard (Prometheus scrapes the five internal services' `/metrics` every 15 s) shows request rate, 5xx rate and p50/p95 latency per service, then LLM outcomes by provider, time to first token, chat latency, questions stopped before the LLM, index size, re-index runs and OCR calls.

![Grafana dashboard](demo/3-grafana-dashboard.jpg)

## 4. Optional: break something

- `docker compose stop llm`, then ask a question: the page shows "askNCU is busy right now", never a stack trace. `docker compose start llm` to recover.
- `docker compose stop chat`: the page shows its "couldn't answer right now" notice; the gateway's `/health` lists chat as down. `docker compose start chat` to recover.
- Show that internal services are unreachable from outside: `curl localhost:8003/health` is refused (as long as the stack was started from `compose.yaml` alone, not with `compose.debug.yaml`), and `curl localhost:8000/metrics` is 404. The gateway is the only port published to the network.

## What not to do

Never run `docker compose down -v` on the real project: the volumes hold the index, the uploaded sources, the OCR cache and the feedback. Use `docker compose stop`.
