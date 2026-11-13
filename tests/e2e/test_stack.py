"""End-to-end test of the Compose stack, with a stub llm (no real LLM call, no real keys).

Skipped unless ASKNCU_E2E=1 (it builds images and needs Docker):
    ASKNCU_E2E=1 uv run pytest tests/e2e -m e2e

It runs ONLY the throwaway project `askncu-e2e` (own volumes, own host ports, test-only admin
secrets in its own env file, so the repo .env is never read) and always removes it with
`down -v`. The project name is hard-coded: never make it configurable, or a mistake could
delete the real project's volumes.
"""

import json
import os
import secrets
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from gateway_service.auth import hash_password

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("ASKNCU_E2E") != "1", reason="set ASKNCU_E2E=1 to run"),
]

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "askncu-e2e"  # hard-coded on purpose
GATEWAY_PORT = 18000
JAEGER_PORT = 26686
PASSWORD = "e2e-" + secrets.token_urlsafe(9)
ADMIN = {"x-askncu-admin": "1"}
CSV = (
    "Question,Answer\n"
    "When does the library close on weekdays?,The library closes at 9 pm on weekdays.\n"
    "How do I get a hostel room?,Apply for a hostel room at the warden's office in July.\n"
    "What is the late fee for exam forms?,The late fee for an exam form is Rs 500.\n"
)


# The shell's environment beats --env-file in Compose interpolation (the repo conftest, for
# one, sets ADMIN_PASSWORD_HASH to ""), so the stack's variables are also passed explicitly,
# and anything that could carry a real secret is dropped from the child's environment.
E2E_ENV: dict[str, str] = {}
_DROP = ("GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL", "LLM_PROVIDER",
         "LLM_MAX_TOKENS", "LLM_TEMPERATURE", "COMPOSE_PROJECT_NAME", "COMPOSE_FILE")  # fmt: skip


def compose(env_file: Path, *args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in _DROP}
    env.update(E2E_ENV)
    cmd = [
        "docker", "compose", "-p", PROJECT, "--env-file", str(env_file),
        "-f", "compose.yaml", "-f", "compose.e2e.yaml", *args,
    ]  # fmt: skip
    return subprocess.run(
        cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout, check=False
    )


def ps(env_file: Path) -> list[dict]:
    out = compose(env_file, "ps", "--all", "--format", "json").stdout
    return [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    env_file = tmp_path_factory.mktemp("e2e") / "e2e.env"
    E2E_ENV.update(
        {
            "GATEWAY_BIND": "127.0.0.1",
            "GATEWAY_PORT": str(GATEWAY_PORT),
            "JAEGER_PORT": str(JAEGER_PORT),
            "PROMETHEUS_PORT": "29090",
            "GRAFANA_PORT": "23000",
            "GRAFANA_ADMIN_PASSWORD": "e2e",
            "ADMIN_USERNAME": "admin",
            "ADMIN_PASSWORD_HASH": hash_password(PASSWORD),
            "SESSION_SECRET": secrets.token_urlsafe(40),
            "ADMIN_SESSION_HOURS": "8",
            "SEARCH_EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
        }
    )
    env_file.write_text("".join(f"{k}={v}\n" for k, v in E2E_ENV.items()))
    try:
        compose(env_file, "down", "-v", "--remove-orphans")  # leftovers of an aborted run
        up = compose(env_file, "up", "-d", "--build", "--wait", "--wait-timeout", "900",
                     timeout=1800)  # fmt: skip
        assert up.returncode == 0, up.stderr[-3000:]
        yield env_file
    finally:
        compose(env_file, "down", "-v", "--remove-orphans")


@pytest.fixture(scope="module")
def gateway(stack):
    base = f"http://127.0.0.1:{GATEWAY_PORT}"
    deadline = time.time() + 120
    health = {}
    while time.time() < deadline:
        try:
            health = httpx.get(f"{base}/health", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            health = {}
        if health.get("status") == "ok":
            break
        time.sleep(2)
    assert health.get("status") == "ok", health
    with httpx.Client(base_url=base, timeout=60) as client:
        yield client


def wait_search_ready(env_file: Path, timeout: float = 900) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        rows = {r["Service"]: r for r in ps(env_file)}
        if rows.get("search", {}).get("Health") == "healthy":
            return
        time.sleep(5)
    raise AssertionError("search never became ready")


def ask(gateway: httpx.Client, question: str) -> list[dict]:
    events = []
    with gateway.stream("POST", "/chat", json={"question": question, "history": []}) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


@pytest.fixture(scope="module")
def indexed(stack, gateway):
    wait_search_ready(stack)
    login = gateway.post(
        "/admin/api/login", json={"username": "admin", "password": PASSWORD}, headers=ADMIN
    )
    assert login.status_code == 200, login.text
    up = gateway.post(
        "/admin/api/documents",
        params={"filename": "campus-faq.csv"},
        content=CSV.encode(),
        headers=ADMIN,
    )
    assert up.status_code == 200, up.text
    deadline = time.time() + 600
    status = {}
    while time.time() < deadline:
        status = gateway.get("/admin/api/reindex").json()
        if status.get("finished_at") and not status.get("running") and not status.get("queued"):
            break
        time.sleep(2)
    assert status.get("finished_at"), status
    assert not status.get("failed") and not status.get("errors"), status
    docs = gateway.get("/admin/api/documents").json()["documents"]
    assert [d["status"] for d in docs] == ["indexed"], docs
    return docs[0]


def test_chat_answers_with_a_verified_source(gateway, indexed):
    events = ask(gateway, "When does the library close on weekdays?")
    done = events[-1]
    assert done["type"] == "done", events
    assert done["provider"] == "stub"
    assert done["verified"] is True and done["sources"], done
    # FAQ pairs are titled by their question
    assert "library" in done["sources"][0]["title"].lower(), done
    assert any(e["type"] == "delta" for e in events)


def test_a_source_chip_downloads_the_uploaded_file(gateway, indexed):
    done = ask(gateway, "When does the library close on weekdays?")[-1]
    source = done["sources"][0]
    assert source["doc_id"] == indexed["doc_id"], done
    r = gateway.get(f"/sources/{source['doc_id']}")  # what the chip's href points at
    assert r.status_code == 200, r.text
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment;"), disposition
    assert 'filename="campus-faq.csv"' in disposition, disposition  # the upload's title
    assert r.headers["content-type"].startswith("text/csv")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.content == CSV.encode()
    assert gateway.get("/sources/000000000000").status_code == 404


def test_off_topic_is_gated_without_the_llm(gateway, indexed):
    done = ask(gateway, "What is the best way to bake a sourdough pizza in Naples?")[-1]
    assert done["type"] == "done"
    assert done["llm_called"] is False and done["sources"] == []


def test_internal_routes_are_not_served_by_the_gateway(gateway, indexed):
    assert gateway.get("/metrics").status_code == 404
    assert gateway.get("/v1/documents").status_code == 404
    anon = httpx.get(f"{gateway.base_url}/admin/api/documents")
    assert anon.status_code == 401


def test_only_the_gateway_publishes_a_campus_facing_port(stack, indexed):
    published = {}
    for row in ps(stack):
        ports = [p for p in row.get("Publishers") or [] if p.get("PublishedPort")]
        if ports:
            published[row["Service"]] = ports
    assert set(published) == {"gateway", "jaeger", "prometheus", "grafana"}, published
    for service, ports in published.items():
        for p in ports:
            assert p["URL"] == "127.0.0.1", (service, p)


def test_one_trace_spans_gateway_chat_search_and_llm(gateway, indexed):
    ask(gateway, "What is the late fee for exam forms?")
    base = f"http://127.0.0.1:{JAEGER_PORT}"
    wanted = {"gateway", "chat", "search", "llm"}
    seen: set[str] = set()
    deadline = time.time() + 60  # spans are exported in batches
    while time.time() < deadline:
        resp = httpx.get(f"{base}/api/traces", params={"service": "gateway", "limit": 20})
        if resp.status_code == 200:
            for trace in resp.json().get("data", []):
                names = {p["serviceName"] for p in trace["processes"].values()}
                seen |= names
                if wanted <= names:
                    return
        time.sleep(3)
    pytest.fail(f"no single trace had spans from {sorted(wanted)}; saw {sorted(seen)}")


def test_prometheus_scrapes_five_services_and_grafana_has_the_dashboard(gateway, indexed):
    ask(gateway, "When does the library close on weekdays?")
    expected = {"chat", "llm", "search", "documents", "feedback"}
    up: dict[str, str] = {}
    deadline = time.time() + 90  # scrape interval is 15 s
    while time.time() < deadline:
        resp = httpx.get("http://127.0.0.1:29090/api/v1/targets")
        targets = resp.json()["data"]["activeTargets"] if resp.status_code == 200 else []
        up = {t["labels"]["job"]: t["health"] for t in targets}
        if set(up) == expected and set(up.values()) == {"up"}:
            break
        time.sleep(3)
    assert set(up) == expected and set(up.values()) == {"up"}, up  # no gateway job

    found = httpx.get("http://127.0.0.1:23000/api/search", params={"query": "askNCU"}).json()
    assert any(d.get("uid") == "askncu-overview" for d in found), found

    # every dashboard query is valid PromQL, and the request-rate panel has data
    dash = json.loads((ROOT / "observability/grafana/dashboards/askncu.json").read_text())
    for panel in dash["panels"]:
        for target in panel.get("targets", []):
            q = httpx.get("http://127.0.0.1:29090/api/v1/query", params={"query": target["expr"]})
            assert q.json()["status"] == "success", (panel["title"], target["expr"])
    rate = httpx.get(
        "http://127.0.0.1:29090/api/v1/query",
        params={"query": "sum by (job) (http_requests_total)"},
    ).json()["data"]["result"]
    assert {r["metric"]["job"] for r in rate} >= {"chat", "search", "llm"}, rate
