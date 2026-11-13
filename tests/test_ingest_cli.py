"""`python -m askncu.ingest`: starts a run through the documents service and waits for it."""

import io

import httpx
import pytest
from fastapi.testclient import TestClient

from askncu import clients
from askncu.config import Settings
from askncu.ingest.__main__ import main, run
from askncu_core.clients.documents import UNAVAILABLE, DocumentsClient, DocumentsError
from documents_service.app import create_app as create_documents_app
from documents_service.indexer import Indexer
from documents_service.run import IngestReport
from documents_service.settings import Settings as DocumentsSettings


class Scripted:
    """A documents client whose status polls come from a list."""

    def __init__(
        self, statuses, reindex_error=None, status_error=None, before="t0", running_at_start=True
    ):
        self.statuses = list(statuses)
        self.reindex_error = reindex_error
        self.status_error = status_error
        self.reindexed = 0
        self.polls = 0
        self.before = before
        self.running_at_start = running_at_start

    def reindex(self):
        self.reindexed += 1
        if self.reindex_error:
            raise self.reindex_error
        ix = {"running": self.running_at_start, "queued": False, "finished_at": self.before}
        return {"started": True, "queued": False, "indexer": ix}

    def reindex_status(self):
        self.polls += 1
        if self.status_error and self.polls > 1:
            raise self.status_error
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]


def done(**kw):
    return {
        "running": False,
        "queued": False,
        "failed": False,
        "summary": "1 documents: ok",
        "finished_at": "t1",  # differs from Scripted's "t0": a run finished since we started
        **kw,
    }


def go(client, **kw):
    out, err, sleeps = io.StringIO(), io.StringIO(), []
    code = run(client, url="http://docs:1", out=out, err=err, sleep=sleeps.append, **kw)
    return code, out.getvalue(), err.getvalue(), sleeps


def test_waits_until_running_and_queued_are_both_false():
    client = Scripted(
        [
            {"running": True, "queued": False},
            {"running": False, "queued": True},  # a second run queued behind the first
            {"running": True, "queued": False},
            done(
                summary="2 documents: 3 chunks added",
                report={"errors": ["a.pdf: boom"], "warnings": ["page 2 skipped"]},
            ),
        ]
    )
    code, out, err, sleeps = go(client)
    assert code == 0 and err == ""
    assert client.reindexed == 1 and client.polls == 4 and len(sleeps) == 3
    assert out.splitlines() == [
        "2 documents: 3 chunks added",
        "  error: a.pdf: boom",
        "  warning: page 2 skipped",
    ]


def test_a_failed_run_exits_1():
    client = Scripted([done(failed=True, summary="Re-index failed; see the server log.")])
    code, out, err, _ = go(client)
    assert code == 1 and "Re-index failed" in err and out == ""


def test_document_errors_in_the_report_are_printed_but_do_not_fail_the_command():
    code, out, _, _ = go(Scripted([done(report={"errors": ["x"], "warnings": []})]))
    assert code == 0 and "  error: x" in out


@pytest.mark.parametrize("where", ["start", "poll"])
def test_service_down_is_a_friendly_message_and_exit_1(where):
    exc = DocumentsError("busy", 503, UNAVAILABLE, "ConnectError")
    if where == "start":
        client = Scripted([done()], reindex_error=exc)
    else:
        client = Scripted([{"running": True, "queued": False}], status_error=exc)
    code, out, err, _ = go(client)
    assert code == 1 and out == ""
    assert "DOCUMENTS_URL" in err and "http://docs:1" in err and "Start it with" in err
    assert "Traceback" not in err


def test_a_service_error_prints_its_own_detail_not_the_unreachable_hint():
    # e.g. a 403 from a missing internal header or a 400 bad Host: the service IS reachable
    client = Scripted([done()], reindex_error=DocumentsError("error", 403, "Missing header."))
    code, out, err, _ = go(client)
    assert code == 1 and out == ""
    assert err == "error: Missing header.\n"
    assert "isn't reachable" not in err and "Start it" not in err


def test_a_503_from_the_service_itself_is_not_the_unreachable_hint():
    # a 503 sent by the service (no `why`), e.g. search down inside documents
    exc = DocumentsError("busy", 503, "The search service is unavailable.")
    code, _, err, _ = go(Scripted([done()], reindex_error=exc))
    assert code == 1 and "The search service is unavailable." in err
    assert "isn't reachable" not in err


@pytest.mark.parametrize("after", [None, "t0"])
def test_idle_without_a_new_finish_means_the_service_restarted(after):
    client = Scripted([{"running": True, "queued": False}, done(finished_at=after)], before="t0")
    code, out, err, _ = go(client)
    assert code == 1 and out == ""
    assert "restart" in err


def test_a_run_that_finished_before_the_reply_is_not_mistaken_for_a_restart():
    # the run was so quick the start reply already showed it done: the same finished_at
    client = Scripted([done(finished_at="t1")], before="t1", running_at_start=False)
    code, out, err, _ = go(client)
    assert code == 0 and err == "" and "1 documents" in out


def test_gives_up_after_max_wait():
    client = Scripted([{"running": True, "queued": False}])
    ticks = iter(range(0, 1000, 10))
    code, _, err, _ = go(client, clock=lambda: next(ticks), max_wait_s=25)
    assert code == 1 and "gave up" in err


def test_main_uses_the_client_factory_and_exits_with_its_code(monkeypatch, capsys):
    fake = Scripted([done(summary="0 documents")])
    monkeypatch.setattr(clients, "get_documents_client", lambda settings=None: fake)
    monkeypatch.setattr(
        "askncu.ingest.__main__.get_settings",
        lambda: Settings(_env_file=None, documents_url="http://docs:1"),
    )
    monkeypatch.setattr("askncu.ingest.__main__.time.sleep", lambda s: None)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0 and "0 documents" in capsys.readouterr().out


def test_main_with_the_guard_client_never_reaches_a_real_service():
    # The autouse fake refuses every call: if main() reached a real client this would hang.
    with pytest.raises(AssertionError, match="real documents service"):
        main()


def test_real_client_and_app_in_process(tmp_path, monkeypatch):
    ds = DocumentsSettings(
        _env_file=None,
        data_dir=tmp_path / "d",
        sources_dir=tmp_path / "s",
        allowed_hosts=["testserver"],
    )
    app = create_documents_app(
        ds, indexer=Indexer(run=lambda: IngestReport(documents=2), background=False)
    )
    code, out, err, _ = go(DocumentsClient(client=TestClient(app), base_url="http://testserver"))
    assert code == 0 and err == "" and out.startswith("2 documents")


def test_unreachable_real_client_exits_1():
    def refuse(request):
        raise httpx.ConnectError("refused")

    client = DocumentsClient(
        client=httpx.Client(base_url="http://d", transport=httpx.MockTransport(refuse)),
        base_url="http://d",
    )
    code, _, err, _ = go(client)
    assert code == 1 and "isn't reachable" in err
