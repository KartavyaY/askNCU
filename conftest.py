"""Repo-wide test guard: observability never comes from the shell or .env.

Apps build themselves (and read settings) when their module is first imported, so the
values are set at import time, before any test module is collected, for every test dir.
Environment variables beat .env in settings. FEEDBACK_METRICS_ENABLED is left unset: the
feedback service defaults to metrics on.
"""

import os

import pytest

_SAFE_OBSERVABILITY_ENV = {
    "OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "METRICS_ENABLED": "false",
    "LOG_JSON": "false",
    "FEEDBACK_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "FEEDBACK_LOG_JSON": "false",
}
os.environ.update(_SAFE_OBSERVABILITY_ENV)


@pytest.fixture(autouse=True)
def _observability_off(monkeypatch):
    for name, value in _SAFE_OBSERVABILITY_ENV.items():
        monkeypatch.setenv(name, value)
