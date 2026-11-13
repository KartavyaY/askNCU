"""Docker-free checks of compose.yaml, compose.debug.yaml, compose.e2e.yaml, the Prometheus
config, the Grafana dashboard and scripts/seed_volumes.sh. They guard the rules in the file
headers: only the gateway faces the network, secrets stay with their owner, every setting a
compose file sets is a real field, and the dashboard only asks for metrics that exist."""

import importlib
import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SERVICES = {  # compose service -> (env prefix, settings module)
    "gateway": ("GATEWAY_", "gateway_service.settings"),
    "chat": ("CHAT_", "chat_service.settings"),
    "llm": ("LLM_", "llm_service.settings"),
    "search": ("SEARCH_", "search_service.settings"),
    "documents": ("DOCUMENTS_", "documents_service.settings"),
    "feedback": ("FEEDBACK_", "feedback_service.settings"),
}
INTERNAL = ["chat", "llm", "search", "documents", "feedback"]


class _Loader(yaml.SafeLoader):
    """Safe loader that accepts Compose's custom tags (!override, !reset)."""


def _untag(loader, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_Loader.add_multi_constructor("!", lambda loader, suffix, node: _untag(loader, node))


def load(name: str) -> dict:
    return yaml.load((ROOT / name).read_text(), Loader=_Loader)  # noqa: S506 (safe subclass)


def env_of(service: dict) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        return dict(item.split("=", 1) for item in env)
    return {k: "" if v is None else str(v) for k, v in env.items()}


@pytest.fixture(scope="module")
def base() -> dict:
    return load("compose.yaml")["services"]


# ---------- exposure ----------


def test_only_gateway_and_observability_publish_ports(base):
    assert {n for n, s in base.items() if "ports" in s} == {
        "gateway", "jaeger", "prometheus", "grafana"
    }  # fmt: skip
    for name in INTERNAL:
        assert base[name].get("expose"), name


def test_every_published_port_is_loopback_or_the_gateway_bind(base):
    for name, svc in base.items():
        for port in svc.get("ports", []):
            assert isinstance(port, str), (name, port)
            allowed = ("127.0.0.1:",)
            if name == "gateway":
                allowed += ("${GATEWAY_BIND:-127.0.0.1}:",)
            assert port.startswith(allowed), (name, port)


def test_debug_override_publishes_on_loopback_only():
    for name, svc in load("compose.debug.yaml")["services"].items():
        assert name in INTERNAL
        for port in svc["ports"]:
            assert port.startswith("127.0.0.1:"), (name, port)


# ---------- secrets ----------


@pytest.mark.parametrize("name", ["compose.yaml", "compose.debug.yaml", "compose.e2e.yaml"])
def test_no_env_file_anywhere(name):
    assert not [n for n, s in load(name)["services"].items() if "env_file" in s]


def test_provider_keys_only_on_llm_and_admin_secrets_only_on_gateway(base):
    provider = re.compile(r"^(GEMINI_|GROQ_|LLM_PROVIDER$)")
    admin = re.compile(r"^(ADMIN_|SESSION_SECRET$)")
    for name, svc in base.items():
        names = set(env_of(svc))
        assert bool(any(provider.match(n) for n in names)) == (name == "llm"), name
        assert bool(any(admin.match(n) for n in names)) == (name == "gateway"), name


# ---------- settings ----------


def _fields(module: str) -> set[str]:
    return set(importlib.import_module(module).Settings.model_fields)


@pytest.mark.parametrize("name", sorted(SERVICES))
def test_prefixed_env_names_are_fields_of_the_services_settings(base, name):
    prefix, module = SERVICES[name]
    fields = _fields(module)
    env = env_of(base[name])
    for env_name in env:
        if env_name.startswith(prefix):
            assert env_name[len(prefix) :].lower() in fields, (name, env_name)
        # a URL / log / tracing setting with another service's prefix would be silently ignored
        if env_name.endswith(("_URL", "_LOG_JSON", "_OTEL_EXPORTER_OTLP_ENDPOINT")):
            assert env_name.startswith(prefix), (name, env_name)
    # every service turns on JSON logs and sends traces to Jaeger
    for suffix in ("_OTEL_EXPORTER_OTLP_ENDPOINT", "_LOG_JSON"):
        assert prefix + suffix.lstrip("_") in env, (name, suffix)


def test_other_env_names_are_aliases_of_the_owners_settings(base):
    for name, names in {
        "gateway": [
            "ADMIN_USERNAME", "ADMIN_PASSWORD_HASH", "SESSION_SECRET", "ADMIN_SESSION_HOURS",
        ],
        "llm": ["GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL"],
    }.items():  # fmt: skip
        model = importlib.import_module(SERVICES[name][1]).Settings
        aliases = set()
        for field in model.model_fields.values():
            va = field.validation_alias
            aliases |= set(getattr(va, "choices", [va]))
        for n in names:
            assert n in aliases and n in env_of(base[name]), (name, n)


def test_every_compose_service_url_points_at_a_known_service(base):
    hosts = {"llm": 8002, "search": 8003, "chat": 8001, "documents": 8004, "feedback": 8005}
    for name, svc in base.items():
        for k, v in env_of(svc).items():
            if k.endswith("_URL"):
                m = re.fullmatch(r"http://(\w+):(\d+)", v)
                assert m and hosts[m[1]] == int(m[2]), (name, k, v)


# ---------- prometheus ----------


def test_prometheus_targets_are_allowed_hosts_of_their_service():
    cfg = yaml.safe_load((ROOT / "observability/prometheus.yml").read_text())
    jobs = {}
    for job in cfg["scrape_configs"]:
        for sc in job["static_configs"]:
            for target in sc["targets"]:
                host, port = target.split(":")
                jobs[job["job_name"]] = (host, int(port))
    assert set(jobs) == set(INTERNAL)  # the gateway serves no /metrics, so it isn't scraped
    for job, (host, _port) in jobs.items():
        allowed = importlib.import_module(SERVICES[job][1]).Settings(_env_file=None).allowed_hosts
        assert host in allowed, (job, host, allowed)


# ---------- e2e override ----------


def test_e2e_override_never_uses_the_local_image_tags():
    services = load("compose.e2e.yaml")["services"]
    assert services
    for name, svc in services.items():
        assert "image" in svc, name
        assert not svc["image"].endswith(":local"), (name, svc["image"])
    built = {n for n, s in load("compose.yaml")["services"].items() if "build" in s}
    assert built == set(SERVICES)
    assert built <= set(services)  # every built service has its own tag in the override
    assert all(svc["image"].endswith(":e2e") for svc in services.values())


# ---------- dashboard ----------

_SUFFIXES = ("_total", "_bucket", "_count", "_sum", "_created")


def _base_name(name: str) -> str:
    for s in _SUFFIXES:
        if name.endswith(s):
            return name[: -len(s)]
    return name


def dashboard_metrics() -> set[str]:
    dash = json.loads((ROOT / "observability/grafana/dashboards/askncu.json").read_text())
    found: set[str] = set()
    for panel in dash["panels"]:
        for target in panel.get("targets", []):
            expr = re.sub(r'"[^"]*"', '""', target["expr"])  # drop label values
            found |= {t for t in re.findall(r"[a-zA-Z_:][a-zA-Z0-9_:]*", expr) if "_" in t}
    return {_base_name(t) for t in found - {"histogram_quantile"}}


# metric family -> the services whose /metrics must expose it
HTTP = set(INTERNAL)
OWNERS = {
    "http_requests": HTTP,
    "http_request_duration_seconds": HTTP,
    "llm_requests": {"llm"},
    "llm_time_to_first_token_seconds": {"llm"},
    "chat_latency_seconds": {"chat"},
    "retrieval_gated": {"search"},
    "search_index_chunks": {"search"},
    "reindex_runs": {"documents"},
    "reindex_duration_seconds": {"documents"},
    "ocr_calls": {"documents"},
}


@pytest.fixture(scope="module")
def exposed(tmp_path_factory) -> dict[str, set[str]]:
    """The metric families each service app serves on /metrics (built in-process)."""
    from chat_service.app import create_app as chat_app
    from chat_service.settings import Settings as ChatSettings
    from documents_service.app import create_app as documents_app
    from documents_service.settings import Settings as DocumentsSettings
    from feedback_service.app import create_app as feedback_app
    from feedback_service.settings import Settings as FeedbackSettings
    from llm_service.app import create_app as llm_app
    from llm_service.settings import Settings as LLMSettings
    from search_service.app import create_app as search_app
    from search_service.settings import Settings as SearchSettings

    tmp = tmp_path_factory.mktemp("metrics")
    common = {"_env_file": None, "allowed_hosts": ["testserver"], "metrics_enabled": True}
    apps = {
        "chat": chat_app(ChatSettings(**common)),
        "llm": llm_app(LLMSettings(**common)),
        "search": search_app(SearchSettings(**common, data_dir=tmp / "s", warmup=False)),
        "documents": documents_app(
            DocumentsSettings(**common, data_dir=tmp / "d", sources_dir=tmp / "src")
        ),
        "feedback": feedback_app(FeedbackSettings(**common, data_dir=tmp / "f")),
    }
    out: dict[str, set[str]] = {}
    for name, app in apps.items():
        with TestClient(app) as client:
            client.get("/health")  # one request so the HTTP series exist
            body = client.get("/metrics")
        assert body.status_code == 200, name
        out[name] = {
            _base_name(m[1]) for m in re.finditer(r"^# TYPE (\S+) ", body.text, re.MULTILINE)
        }
    return out


def test_every_dashboard_metric_is_served_by_its_service(exposed):
    used = dashboard_metrics()
    assert used, "no metric found in the dashboard"
    assert used <= set(OWNERS), f"add these to OWNERS: {sorted(used - set(OWNERS))}"
    for metric in used:
        for service in OWNERS[metric]:
            assert metric in exposed[service], (metric, service, sorted(exposed[service]))


def test_dashboard_http_panels_exclude_probe_routes():
    dash = json.loads((ROOT / "observability/grafana/dashboards/askncu.json").read_text())
    http_exprs = [
        t["expr"]
        for p in dash["panels"]
        for t in p.get("targets", [])
        if "http_request" in t["expr"]
    ]
    assert http_exprs
    for expr in http_exprs:
        assert 'route!~"/metrics|/health|/ready"' in expr, expr


# ---------- seed script ----------

SEED = ROOT / "scripts/seed_volumes.sh"


def test_seed_script_is_valid_bash():
    for shell in ("/bin/bash", "bash"):
        assert subprocess.run([shell, "-n", str(SEED)], check=False).returncode == 0


def test_seed_help_prints_only_the_comment_block():
    out = subprocess.run(["bash", str(SEED), "--help"], capture_output=True, text=True, check=False)
    assert out.returncode == 0
    assert "--force" in out.stdout and "--hf-cache" in out.stdout
    assert "name: askncu" in out.stdout or "`askncu`" in out.stdout
    assert "set -euo" not in out.stdout and "#!/" not in out.stdout
    assert not any(line.startswith("#") for line in out.stdout.splitlines())


def test_seed_unknown_option_fails_without_touching_docker():
    out = subprocess.run(
        ["bash", str(SEED), "--bogus"], capture_output=True, text=True, check=False
    )
    assert out.returncode != 0
    assert "Unknown option" in out.stderr
